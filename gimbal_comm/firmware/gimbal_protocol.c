#include "gimbal_protocol.h"

#include <string.h>


uint16_t gimbal_crc16_ccitt_false(const uint8_t *data, size_t length)
{
    uint16_t crc = 0xFFFFu;
    size_t i;
    uint8_t bit;

    for (i = 0u; i < length; ++i) {
        crc ^= (uint16_t)data[i] << 8;

        for (bit = 0u; bit < 8u; ++bit) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }

    return crc;
}

void gimbal_write_u16_le(uint8_t *dst, uint16_t value)
{
    dst[0] = (uint8_t)(value & 0xFFu);
    dst[1] = (uint8_t)((value >> 8) & 0xFFu);
}

void gimbal_write_i16_le(uint8_t *dst, int16_t value)
{
    gimbal_write_u16_le(dst, (uint16_t)value);
}

void gimbal_write_u32_le(uint8_t *dst, uint32_t value)
{
    dst[0] = (uint8_t)(value & 0xFFu);
    dst[1] = (uint8_t)((value >> 8) & 0xFFu);
    dst[2] = (uint8_t)((value >> 16) & 0xFFu);
    dst[3] = (uint8_t)((value >> 24) & 0xFFu);
}

void gimbal_write_i32_le(uint8_t *dst, int32_t value)
{
    gimbal_write_u32_le(dst, (uint32_t)value);
}

uint16_t gimbal_read_u16_le(const uint8_t *src)
{
    return (uint16_t)src[0] | ((uint16_t)src[1] << 8);
}

int16_t gimbal_read_i16_le(const uint8_t *src)
{
    return (int16_t)gimbal_read_u16_le(src);
}

uint32_t gimbal_read_u32_le(const uint8_t *src)
{
    return (uint32_t)src[0]
        | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16)
        | ((uint32_t)src[3] << 24);
}

int32_t gimbal_read_i32_le(const uint8_t *src)
{
    return (int32_t)gimbal_read_u32_le(src);
}

size_t gimbal_encode_packet(
    const gimbal_packet_t *packet,
    uint8_t *output,
    size_t output_capacity
)
{
    uint8_t *header;
    uint16_t crc;
    size_t frame_size;

    if ((packet == NULL) || (output == NULL)) {
        return 0u;
    }

    if (packet->payload_length > GIMBAL_MAX_PAYLOAD) {
        return 0u;
    }

    frame_size = GIMBAL_FRAME_OVERHEAD + packet->payload_length;
    if (output_capacity < frame_size) {
        return 0u;
    }

    output[0] = GIMBAL_SOF_0;
    output[1] = GIMBAL_SOF_1;

    header = &output[2];
    header[0] = packet->version;
    header[1] = packet->command;
    header[2] = packet->flags;
    gimbal_write_u16_le(&header[3], packet->sequence);
    gimbal_write_u16_le(&header[5], packet->payload_length);

    if (packet->payload_length > 0u) {
        memcpy(
            &output[2u + GIMBAL_HEADER_SIZE],
            packet->payload,
            packet->payload_length
        );
    }

    crc = gimbal_crc16_ccitt_false(
        &output[2],
        GIMBAL_HEADER_SIZE + packet->payload_length
    );

    gimbal_write_u16_le(
        &output[2u + GIMBAL_HEADER_SIZE + packet->payload_length],
        crc
    );

    return frame_size;
}

void gimbal_parser_init(gimbal_parser_t *parser)
{
    if (parser == NULL) {
        return;
    }

    memset(parser, 0, sizeof(*parser));
    parser->state = GIMBAL_PARSE_WAIT_SOF_0;
}

static void gimbal_parser_restart(gimbal_parser_t *parser, uint8_t byte)
{
    parser->header_index = 0u;
    parser->payload_index = 0u;
    parser->payload_length = 0u;

    if (byte == GIMBAL_SOF_0) {
        parser->state = GIMBAL_PARSE_WAIT_SOF_1;
    } else {
        parser->state = GIMBAL_PARSE_WAIT_SOF_0;
    }
}

bool gimbal_parser_feed_byte(
    gimbal_parser_t *parser,
    uint8_t byte,
    gimbal_packet_t *packet_out
)
{
    uint8_t crc_input[GIMBAL_HEADER_SIZE + GIMBAL_MAX_PAYLOAD];
    uint16_t received_crc;
    uint16_t calculated_crc;

    if ((parser == NULL) || (packet_out == NULL)) {
        return false;
    }

    switch (parser->state) {
    case GIMBAL_PARSE_WAIT_SOF_0:
        if (byte == GIMBAL_SOF_0) {
            parser->state = GIMBAL_PARSE_WAIT_SOF_1;
        }
        break;

    case GIMBAL_PARSE_WAIT_SOF_1:
        if (byte == GIMBAL_SOF_1) {
            parser->header_index = 0u;
            parser->state = GIMBAL_PARSE_HEADER;
        } else if (byte != GIMBAL_SOF_0) {
            parser->state = GIMBAL_PARSE_WAIT_SOF_0;
        }
        break;

    case GIMBAL_PARSE_HEADER:
        parser->header[parser->header_index++] = byte;

        if (parser->header_index >= GIMBAL_HEADER_SIZE) {
            parser->current.version = parser->header[0];
            parser->current.command = parser->header[1];
            parser->current.flags = parser->header[2];
            parser->current.sequence = gimbal_read_u16_le(&parser->header[3]);
            parser->payload_length = gimbal_read_u16_le(&parser->header[5]);
            parser->current.payload_length = parser->payload_length;

            if (
                (parser->current.version != GIMBAL_PROTOCOL_VERSION)
                || (parser->payload_length > GIMBAL_MAX_PAYLOAD)
            ) {
                parser->parse_error_count++;
                gimbal_parser_restart(parser, byte);
            } else if (parser->payload_length == 0u) {
                parser->state = GIMBAL_PARSE_CRC_0;
            } else {
                parser->payload_index = 0u;
                parser->state = GIMBAL_PARSE_PAYLOAD;
            }
        }
        break;

    case GIMBAL_PARSE_PAYLOAD:
        parser->current.payload[parser->payload_index++] = byte;
        if (parser->payload_index >= parser->payload_length) {
            parser->state = GIMBAL_PARSE_CRC_0;
        }
        break;

    case GIMBAL_PARSE_CRC_0:
        parser->crc_bytes[0] = byte;
        parser->state = GIMBAL_PARSE_CRC_1;
        break;

    case GIMBAL_PARSE_CRC_1:
        parser->crc_bytes[1] = byte;
        received_crc = gimbal_read_u16_le(parser->crc_bytes);

        memcpy(crc_input, parser->header, GIMBAL_HEADER_SIZE);
        if (parser->payload_length > 0u) {
            memcpy(
                &crc_input[GIMBAL_HEADER_SIZE],
                parser->current.payload,
                parser->payload_length
            );
        }

        calculated_crc = gimbal_crc16_ccitt_false(
            crc_input,
            GIMBAL_HEADER_SIZE + parser->payload_length
        );

        if (received_crc == calculated_crc) {
            *packet_out = parser->current;
            parser->state = GIMBAL_PARSE_WAIT_SOF_0;
            parser->header_index = 0u;
            parser->payload_index = 0u;
            parser->payload_length = 0u;
            return true;
        }

        parser->crc_error_count++;
        gimbal_parser_restart(parser, byte);
        break;

    default:
        parser->parse_error_count++;
        gimbal_parser_restart(parser, byte);
        break;
    }

    return false;
}
