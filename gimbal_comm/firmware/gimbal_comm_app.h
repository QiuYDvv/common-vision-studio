#ifndef GIMBAL_COMM_APP_H
#define GIMBAL_COMM_APP_H

#include "gimbal_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t target_angle_centi_deg;
    int32_t actual_angle_centi_deg;
    int32_t target_gz_centi_dps;
    int32_t actual_gz_centi_dps;
    int16_t motorR_target_velocity;
    int16_t motorR_actual_velocity;
    int16_t motorL_target_velocity;
    int16_t motorL_actual_velocity;
    uint16_t status_flags;
    uint8_t fault_code;
} gimbal_telemetry_data_t;

typedef struct {
    uint32_t (*millis)(void);
    void (*uart_send)(const uint8_t *data, size_t length);

    void (*set_control)(
        int32_t target_angle_centi_deg,
        int32_t target_gz_centi_dps,
        int16_t motorR_target_velocity,
        int16_t motorL_target_velocity,
        bool enable,
        bool laser_on
    );

    void (*emergency_stop)(void);
    bool (*clear_emergency_stop)(void);
    void (*read_telemetry)(gimbal_telemetry_data_t *output);
} gimbal_platform_callbacks_t;

typedef struct {
    gimbal_parser_t parser;
    gimbal_platform_callbacks_t callbacks;

    uint32_t heartbeat_timeout_ms;
    uint32_t telemetry_period_ms;
    uint32_t last_heartbeat_ms;
    uint32_t last_telemetry_ms;

    uint16_t tx_sequence;
    uint16_t last_control_sequence;
    bool heartbeat_received;
    bool estop_latched;
} gimbal_comm_app_t;

void gimbal_comm_app_init(
    gimbal_comm_app_t *app,
    const gimbal_platform_callbacks_t *callbacks,
    uint32_t heartbeat_timeout_ms,
    uint32_t telemetry_period_ms
);

void gimbal_comm_app_feed_rx(
    gimbal_comm_app_t *app,
    const uint8_t *data,
    size_t length
);

void gimbal_comm_app_tick(gimbal_comm_app_t *app);

void gimbal_comm_app_send_fault(
    gimbal_comm_app_t *app,
    uint16_t code,
    uint8_t severity,
    uint32_t detail
);

#ifdef __cplusplus
}
#endif

#endif
