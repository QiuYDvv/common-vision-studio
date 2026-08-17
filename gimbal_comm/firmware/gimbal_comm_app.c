#include "gimbal_comm_app.h"

#include <string.h>


static uint16_t next_sequence(gimbal_comm_app_t *app)
{
    app->tx_sequence++;
    return app->tx_sequence;
}

static void send_packet(
    gimbal_comm_app_t *app,
    uint8_t command,
    const uint8_t *payload,
    uint16_t payload_length
)
{
    gimbal_packet_t packet;
    uint8_t frame[GIMBAL_MAX_FRAME_SIZE];
    size_t frame_length;

    if ((app == NULL) || (app->callbacks.uart_send == NULL)) {
        return;
    }

    memset(&packet, 0, sizeof(packet));
    packet.version = GIMBAL_PROTOCOL_VERSION;
    packet.command = command;
    packet.sequence = next_sequence(app);
    packet.payload_length = payload_length;

    if ((payload != NULL) && (payload_length > 0u)) {
        memcpy(packet.payload, payload, payload_length);
    }

    frame_length = gimbal_encode_packet(
        &packet,
        frame,
        sizeof(frame)
    );

    if (frame_length > 0u) {
        app->callbacks.uart_send(frame, frame_length);
    }
}

static void send_ack(
    gimbal_comm_app_t *app,
    uint16_t acknowledged_sequence,
    uint8_t status
)
{
    uint8_t payload[3];

    gimbal_write_u16_le(&payload[0], acknowledged_sequence);
    payload[2] = status;

    send_packet(app, GIMBAL_CMD_ACK, payload, sizeof(payload));
}

static void send_telemetry(gimbal_comm_app_t *app)
{
    gimbal_telemetry_data_t data;
    uint8_t payload[33];
    uint32_t now_ms;

    memset(&data, 0, sizeof(data));

    if (app->callbacks.read_telemetry != NULL) {
        app->callbacks.read_telemetry(&data);
    }

    if (app->estop_latched) {
        data.status_flags |= GIMBAL_STATUS_ESTOP_ACTIVE;
    }

    if (app->heartbeat_received) {
        data.status_flags |= GIMBAL_STATUS_HEARTBEAT_OK;
    }

    now_ms = app->callbacks.millis();

    gimbal_write_i32_le(&payload[0], data.target_angle_centi_deg);
    gimbal_write_i32_le(&payload[4], data.actual_angle_centi_deg);
    gimbal_write_i32_le(&payload[8], data.target_gz_centi_dps);
    gimbal_write_i32_le(&payload[12], data.actual_gz_centi_dps);
    gimbal_write_i16_le(&payload[16], data.motorR_target_velocity);
    gimbal_write_i16_le(&payload[18], data.motorR_actual_velocity);
    gimbal_write_i16_le(&payload[20], data.motorL_target_velocity);
    gimbal_write_i16_le(&payload[22], data.motorL_actual_velocity);
    gimbal_write_u16_le(&payload[24], data.status_flags);
    payload[26] = data.fault_code;
    gimbal_write_u32_le(&payload[27], now_ms);
    gimbal_write_u16_le(&payload[31], app->last_control_sequence);

    send_packet(app, GIMBAL_CMD_TELEMETRY, payload, sizeof(payload));
}

static void force_estop(gimbal_comm_app_t *app)
{
    app->estop_latched = true;

    if (app->callbacks.emergency_stop != NULL) {
        app->callbacks.emergency_stop();
    }

    if (app->callbacks.set_control != NULL) {
        app->callbacks.set_control(0, 0, 0, 0, false, false);
    }
}

static void handle_packet(gimbal_comm_app_t *app, const gimbal_packet_t *packet)
{
    uint8_t ack_status = GIMBAL_ACK_OK;
    bool ack_requested;

    ack_requested = (packet->flags & GIMBAL_FLAG_ACK_REQUEST) != 0u;

    switch (packet->command) {
    case GIMBAL_CMD_CONTROL_SETPOINT:
        if (packet->payload_length != 13u) {
            ack_status = GIMBAL_ACK_BAD_PAYLOAD;
            break;
        }

        if (app->estop_latched) {
            ack_status = GIMBAL_ACK_ESTOP_ACTIVE;
            break;
        }

        if (app->callbacks.set_control != NULL) {
            int32_t target_angle_centi_deg = gimbal_read_i32_le(&packet->payload[0]);
            int32_t target_gz_centi_dps = gimbal_read_i32_le(&packet->payload[4]);
            int16_t motorR_target_velocity = gimbal_read_i16_le(&packet->payload[8]);
            int16_t motorL_target_velocity = gimbal_read_i16_le(&packet->payload[10]);
            uint8_t control_flags = packet->payload[12];

            app->callbacks.set_control(
                target_angle_centi_deg,
                target_gz_centi_dps,
                motorR_target_velocity,
                motorL_target_velocity,
                (control_flags & GIMBAL_CONTROL_ENABLE) != 0u,
                (control_flags & GIMBAL_CONTROL_LASER_ON) != 0u
            );
            app->last_control_sequence = packet->sequence;
        }
        break;

    case GIMBAL_CMD_HEARTBEAT:
        if (packet->payload_length != 4u) {
            ack_status = GIMBAL_ACK_BAD_PAYLOAD;
            break;
        }

        app->last_heartbeat_ms = app->callbacks.millis();
        app->heartbeat_received = true;
        break;

    case GIMBAL_CMD_EMERGENCY_STOP:
        if (packet->payload_length != 0u) {
            ack_status = GIMBAL_ACK_BAD_PAYLOAD;
            break;
        }

        force_estop(app);
        break;

    case GIMBAL_CMD_CLEAR_EMERGENCY_STOP:
        if (packet->payload_length != 0u) {
            ack_status = GIMBAL_ACK_BAD_PAYLOAD;
            break;
        }

        if (
            (app->callbacks.clear_emergency_stop != NULL)
            && app->callbacks.clear_emergency_stop()
        ) {
            app->estop_latched = false;
        } else {
            ack_status = GIMBAL_ACK_BUSY;
        }
        break;

    case GIMBAL_CMD_REQUEST_TELEMETRY:
        if (packet->payload_length != 0u) {
            ack_status = GIMBAL_ACK_BAD_PAYLOAD;
            break;
        }

        send_telemetry(app);
        break;

    default:
        ack_status = GIMBAL_ACK_BAD_COMMAND;
        break;
    }

    if (ack_requested) {
        send_ack(app, packet->sequence, ack_status);
    }
}

void gimbal_comm_app_init(
    gimbal_comm_app_t *app,
    const gimbal_platform_callbacks_t *callbacks,
    uint32_t heartbeat_timeout_ms,
    uint32_t telemetry_period_ms
)
{
    if ((app == NULL) || (callbacks == NULL)) {
        return;
    }

    memset(app, 0, sizeof(*app));
    app->callbacks = *callbacks;
    app->heartbeat_timeout_ms = heartbeat_timeout_ms;
    app->telemetry_period_ms = telemetry_period_ms;
    gimbal_parser_init(&app->parser);

    /* 上电默认急停，收到心跳且上层显式清除后才能运动。 */
    force_estop(app);
}

void gimbal_comm_app_feed_rx(
    gimbal_comm_app_t *app,
    const uint8_t *data,
    size_t length
)
{
    size_t index;
    gimbal_packet_t packet;

    if ((app == NULL) || (data == NULL)) {
        return;
    }

    for (index = 0u; index < length; ++index) {
        if (gimbal_parser_feed_byte(&app->parser, data[index], &packet)) {
            handle_packet(app, &packet);
        }
    }
}

void gimbal_comm_app_tick(gimbal_comm_app_t *app)
{
    uint32_t now_ms;

    if ((app == NULL) || (app->callbacks.millis == NULL)) {
        return;
    }

    now_ms = app->callbacks.millis();

    if (
        app->heartbeat_received
        && ((uint32_t)(now_ms - app->last_heartbeat_ms) > app->heartbeat_timeout_ms)
    ) {
        app->heartbeat_received = false;
        force_estop(app);
    }

    if ((uint32_t)(now_ms - app->last_telemetry_ms) >= app->telemetry_period_ms) {
        app->last_telemetry_ms = now_ms;
        send_telemetry(app);
    }
}

void gimbal_comm_app_send_fault(
    gimbal_comm_app_t *app,
    uint16_t code,
    uint8_t severity,
    uint32_t detail
)
{
    uint8_t payload[7];

    gimbal_write_u16_le(&payload[0], code);
    payload[2] = severity;
    gimbal_write_u32_le(&payload[3], detail);

    send_packet(app, GIMBAL_CMD_FAULT, payload, sizeof(payload));
}
