#ifndef GIMBAL_PROTOCOL_H
#define GIMBAL_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GIMBAL_SOF_0                0xAAu
#define GIMBAL_SOF_1                0x55u
#define GIMBAL_PROTOCOL_VERSION     1u
#define GIMBAL_MAX_PAYLOAD          128u
#define GIMBAL_HEADER_SIZE          7u
#define GIMBAL_FRAME_OVERHEAD       (2u + GIMBAL_HEADER_SIZE + 2u)
#define GIMBAL_MAX_FRAME_SIZE       (GIMBAL_FRAME_OVERHEAD + GIMBAL_MAX_PAYLOAD)

#define GIMBAL_FLAG_ACK_REQUEST     0x01u

#define GIMBAL_CMD_CONTROL_SETPOINT     0x01u
#define GIMBAL_CMD_HEARTBEAT            0x02u
#define GIMBAL_CMD_EMERGENCY_STOP       0x03u
#define GIMBAL_CMD_CLEAR_EMERGENCY_STOP 0x04u
#define GIMBAL_CMD_REQUEST_TELEMETRY    0x05u
#define GIMBAL_CMD_ACK                  0x80u
#define GIMBAL_CMD_TELEMETRY            0x81u
#define GIMBAL_CMD_FAULT                0x82u

#define GIMBAL_ACK_OK               0u
#define GIMBAL_ACK_BAD_COMMAND      1u
#define GIMBAL_ACK_BAD_PAYLOAD      2u
#define GIMBAL_ACK_ESTOP_ACTIVE     3u
#define GIMBAL_ACK_BUSY             4u
#define GIMBAL_ACK_INTERNAL_ERROR   5u

#define GIMBAL_CONTROL_ENABLE       (1u << 0)
#define GIMBAL_CONTROL_LASER_ON     (1u << 1)

#define GIMBAL_STATUS_ENABLED       (1u << 0)
#define GIMBAL_STATUS_ESTOP_ACTIVE  (1u << 1)
#define GIMBAL_STATUS_LASER_ON      (1u << 2)
#define GIMBAL_STATUS_PAN_LIMIT     (1u << 3)
#define GIMBAL_STATUS_TILT_LIMIT    (1u << 4)
#define GIMBAL_STATUS_HEARTBEAT_OK  (1u << 5)

typedef struct {
    uint8_t version;
    uint8_t command;
    uint8_t flags;
    uint16_t sequence;
    uint16_t payload_length;
    uint8_t payload[GIMBAL_MAX_PAYLOAD];
} gimbal_packet_t;

typedef enum {
    GIMBAL_PARSE_WAIT_SOF_0 = 0,
    GIMBAL_PARSE_WAIT_SOF_1,
    GIMBAL_PARSE_HEADER,
    GIMBAL_PARSE_PAYLOAD,
    GIMBAL_PARSE_CRC_0,
    GIMBAL_PARSE_CRC_1
} gimbal_parse_state_t;

typedef struct {
    gimbal_parse_state_t state;
    uint8_t header[GIMBAL_HEADER_SIZE];
    uint16_t header_index;
    uint16_t payload_index;
    uint16_t payload_length;
    uint8_t crc_bytes[2];
    gimbal_packet_t current;
    uint32_t crc_error_count;
    uint32_t parse_error_count;
} gimbal_parser_t;

uint16_t gimbal_crc16_ccitt_false(const uint8_t *data, size_t length);

size_t gimbal_encode_packet(
    const gimbal_packet_t *packet,
    uint8_t *output,
    size_t output_capacity
);

void gimbal_parser_init(gimbal_parser_t *parser);

bool gimbal_parser_feed_byte(
    gimbal_parser_t *parser,
    uint8_t byte,
    gimbal_packet_t *packet_out
);

void gimbal_write_u16_le(uint8_t *dst, uint16_t value);
void gimbal_write_i16_le(uint8_t *dst, int16_t value);
void gimbal_write_u32_le(uint8_t *dst, uint32_t value);
void gimbal_write_i32_le(uint8_t *dst, int32_t value);

uint16_t gimbal_read_u16_le(const uint8_t *src);
int16_t gimbal_read_i16_le(const uint8_t *src);
uint32_t gimbal_read_u32_le(const uint8_t *src);
int32_t gimbal_read_i32_le(const uint8_t *src);

#ifdef __cplusplus
}
#endif

#endif
