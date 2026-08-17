#include "gimbal_comm_app.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static uint32_t g_now_ms;
static uint8_t g_tx[8][GIMBAL_MAX_FRAME_SIZE];
static size_t g_tx_length[8];
static size_t g_tx_count;
static size_t g_set_control_count;
static int32_t g_target_angle;
static int32_t g_target_gz;
static int16_t g_motor_r;
static int16_t g_motor_l;
static bool g_enable;
static bool g_laser;
static size_t g_estop_count;
static bool g_clear_allowed = true;

static uint32_t host_millis(void)
{
    return g_now_ms;
}

static void host_uart_send(const uint8_t *data, size_t length)
{
    assert(g_tx_count < 8u);
    assert(length <= GIMBAL_MAX_FRAME_SIZE);
    memcpy(g_tx[g_tx_count], data, length);
    g_tx_length[g_tx_count] = length;
    g_tx_count++;
}

static void host_set_control(
    int32_t target_angle,
    int32_t target_gz,
    int16_t motor_r,
    int16_t motor_l,
    bool enable,
    bool laser_on
)
{
    g_set_control_count++;
    g_target_angle = target_angle;
    g_target_gz = target_gz;
    g_motor_r = motor_r;
    g_motor_l = motor_l;
    g_enable = enable;
    g_laser = laser_on;
}

static void host_emergency_stop(void)
{
    g_estop_count++;
}

static bool host_clear_emergency_stop(void)
{
    return g_clear_allowed;
}

static void host_read_telemetry(gimbal_telemetry_data_t *output)
{
    memset(output, 0, sizeof(*output));
    output->target_angle_centi_deg = 1234;
    output->actual_angle_centi_deg = -567;
    output->target_gz_centi_dps = -89;
    output->actual_gz_centi_dps = 321;
    output->motorR_target_velocity = 50;
    output->motorR_actual_velocity = 45;
    output->motorL_target_velocity = -50;
    output->motorL_actual_velocity = -48;
}

static size_t make_packet(
    uint8_t command,
    uint8_t flags,
    uint16_t sequence,
    const uint8_t *payload,
    uint16_t payload_length,
    uint8_t *output
)
{
    gimbal_packet_t packet;
    memset(&packet, 0, sizeof(packet));
    packet.version = GIMBAL_PROTOCOL_VERSION;
    packet.command = command;
    packet.flags = flags;
    packet.sequence = sequence;
    packet.payload_length = payload_length;
    if (payload_length > 0u) {
        memcpy(packet.payload, payload, payload_length);
    }
    return gimbal_encode_packet(&packet, output, GIMBAL_MAX_FRAME_SIZE);
}

static uint8_t find_last_ack_status(void)
{
    gimbal_parser_t parser;
    gimbal_packet_t packet;
    size_t index;
    gimbal_parser_init(&parser);
    for (index = 0u; index < g_tx_count; ++index) {
        size_t byte_index;
        for (byte_index = 0u; byte_index < g_tx_length[index]; ++byte_index) {
            if (gimbal_parser_feed_byte(&parser, g_tx[index][byte_index], &packet)
                && packet.command == GIMBAL_CMD_ACK) {
                assert(packet.payload_length == 3u);
                return packet.payload[2];
            }
        }
    }
    return 0xFFu;
}

static void test_golden_frame(void)
{
    gimbal_packet_t packet;
    uint8_t output[GIMBAL_MAX_FRAME_SIZE];
    static const uint8_t expected[] = {
        0xAAu, 0x55u, 0x01u, 0x01u, 0x01u, 0x34u, 0x12u, 0x0Du, 0x00u,
        0xD2u, 0x04u, 0x00u, 0x00u, 0xC9u, 0xFDu, 0xFFu, 0xFFu,
        0x32u, 0x00u, 0xCEu, 0xFFu, 0x03u, 0x87u, 0x0Du,
    };
    memset(&packet, 0, sizeof(packet));
    packet.version = 1u;
    packet.command = GIMBAL_CMD_CONTROL_SETPOINT;
    packet.flags = GIMBAL_FLAG_ACK_REQUEST;
    packet.sequence = 0x1234u;
    packet.payload_length = 13u;
    packet.payload[0] = 0xD2u;
    packet.payload[1] = 0x04u;
    packet.payload[2] = 0x00u;
    packet.payload[3] = 0x00u;
    packet.payload[4] = 0xC9u;
    packet.payload[5] = 0xFDu;
    packet.payload[6] = 0xFFu;
    packet.payload[7] = 0xFFu;
    packet.payload[8] = 0x32u;
    packet.payload[9] = 0x00u;
    packet.payload[10] = 0xCEu;
    packet.payload[11] = 0xFFu;
    packet.payload[12] = 0x03u;
    assert(gimbal_encode_packet(&packet, output, sizeof(output)) == sizeof(expected));
    assert(memcmp(output, expected, sizeof(expected)) == 0);
}

static void test_response_golden_frames(void)
{
    static const uint8_t expected_heartbeat[] = {
        0xAAu, 0x55u, 0x01u, 0x02u, 0x00u, 0x01u, 0x00u, 0x04u, 0x00u,
        0x04u, 0x03u, 0x02u, 0x01u, 0x5Cu, 0x76u,
    };
    static const uint8_t expected_ack[] = {
        0xAAu, 0x55u, 0x01u, 0x80u, 0x00u, 0x02u, 0x00u, 0x03u, 0x00u,
        0x44u, 0x33u, 0x02u, 0x16u, 0x0Eu,
    };
    static const uint8_t expected_fault[] = {
        0xAAu, 0x55u, 0x01u, 0x82u, 0x00u, 0x04u, 0x00u, 0x07u, 0x00u,
        0x34u, 0x12u, 0x02u, 0x04u, 0x03u, 0x02u, 0x01u, 0x6Fu, 0xA5u,
    };
    uint8_t payload[7];
    uint8_t output[GIMBAL_MAX_FRAME_SIZE];
    size_t length;

    payload[0] = 0x04u;
    payload[1] = 0x03u;
    payload[2] = 0x02u;
    payload[3] = 0x01u;
    length = make_packet(GIMBAL_CMD_HEARTBEAT, 0u, 1u, payload, 4u, output);
    assert(length == sizeof(expected_heartbeat));
    assert(memcmp(output, expected_heartbeat, length) == 0);

    payload[0] = 0x44u;
    payload[1] = 0x33u;
    payload[2] = GIMBAL_ACK_BAD_PAYLOAD;
    length = make_packet(GIMBAL_CMD_ACK, 0u, 2u, payload, 3u, output);
    assert(length == sizeof(expected_ack));
    assert(memcmp(output, expected_ack, length) == 0);

    payload[0] = 0x34u;
    payload[1] = 0x12u;
    payload[2] = 0x02u;
    payload[3] = 0x04u;
    payload[4] = 0x03u;
    payload[5] = 0x02u;
    payload[6] = 0x01u;
    length = make_packet(GIMBAL_CMD_FAULT, 0u, 4u, payload, 7u, output);
    assert(length == sizeof(expected_fault));
    assert(memcmp(output, expected_fault, length) == 0);
}

static void test_parser_resync(void)
{
    gimbal_parser_t parser;
    gimbal_packet_t packet;
    uint8_t frame[GIMBAL_MAX_FRAME_SIZE];
    size_t length;
    size_t index;
    length = make_packet(GIMBAL_CMD_REQUEST_TELEMETRY, 0u, 7u, NULL, 0u, frame);
    gimbal_parser_init(&parser);
    assert(!gimbal_parser_feed_byte(&parser, 0x10u, &packet));
    for (index = 0u; index < length; ++index) {
        if (index + 1u == length) {
            assert(gimbal_parser_feed_byte(&parser, frame[index], &packet));
        } else {
            assert(!gimbal_parser_feed_byte(&parser, frame[index], &packet));
        }
    }
    assert(packet.sequence == 7u);
}

static void test_application_safety(void)
{
    gimbal_comm_app_t app;
    gimbal_platform_callbacks_t callbacks = {
        host_millis,
        host_uart_send,
        host_set_control,
        host_emergency_stop,
        host_clear_emergency_stop,
        host_read_telemetry,
    };
    uint8_t frame[GIMBAL_MAX_FRAME_SIZE];
    uint8_t heartbeat[4] = {0u, 0u, 0u, 0u};
    uint8_t control[13] = {
        0xD2u, 0x04u, 0x00u, 0x00u,
        0xC9u, 0xFDu, 0xFFu, 0xFFu,
        0x32u, 0x00u, 0xCEu, 0xFFu,
        GIMBAL_CONTROL_ENABLE,
    };
    size_t length;

    g_now_ms = 0u;
    g_tx_count = 0u;
    g_set_control_count = 0u;
    g_estop_count = 0u;
    gimbal_comm_app_init(&app, &callbacks, 300u, 50u);
    assert(app.estop_latched);
    assert(g_enable == false);
    assert(g_laser == false);

    length = make_packet(
        GIMBAL_CMD_CONTROL_SETPOINT,
        GIMBAL_FLAG_ACK_REQUEST,
        10u,
        control,
        sizeof(control),
        frame
    );
    gimbal_comm_app_feed_rx(&app, frame, length);
    assert(g_set_control_count == 1u);
    assert(g_target_angle == 0);
    assert(g_target_gz == 0);
    assert(g_motor_r == 0);
    assert(g_motor_l == 0);
    assert(g_enable == false);
    assert(app.last_control_sequence == 0u);
    assert(find_last_ack_status() == GIMBAL_ACK_ESTOP_ACTIVE);

    length = make_packet(GIMBAL_CMD_HEARTBEAT, 0u, 11u, heartbeat, sizeof(heartbeat), frame);
    gimbal_comm_app_feed_rx(&app, frame, length);
    length = make_packet(GIMBAL_CMD_CLEAR_EMERGENCY_STOP, GIMBAL_FLAG_ACK_REQUEST, 12u, NULL, 0u, frame);
    gimbal_comm_app_feed_rx(&app, frame, length);
    assert(!app.estop_latched);

    length = make_packet(GIMBAL_CMD_CONTROL_SETPOINT, 0u, 13u, control, sizeof(control), frame);
    gimbal_comm_app_feed_rx(&app, frame, length);
    assert(g_set_control_count == 2u);
    assert(g_target_angle == 1234);
    assert(g_target_gz == -567);
    assert(g_motor_r == 50);
    assert(g_motor_l == -50);
    assert(app.last_control_sequence == 13u);

    g_now_ms = 301u;
    gimbal_comm_app_tick(&app);
    assert(app.estop_latched);
    assert(g_estop_count >= 2u);
    assert(!g_enable);
    assert(!g_laser);
    assert(g_target_angle == 0);
    assert(g_target_gz == 0);
    assert(g_motor_r == 0);
    assert(g_motor_l == 0);
}

int main(void)
{
    test_golden_frame();
    test_response_golden_frames();
    test_parser_resync();
    test_application_safety();
    return 0;
}
