/*
 * 平台接入示例。将占位函数替换为STM32 HAL、MSPM0 DriverLib或其他驱动。
 */

#include "gimbal_comm_app.h"

static gimbal_comm_app_t g_comm;

static uint32_t platform_millis(void)
{
    /* STM32示例：return HAL_GetTick(); */
    return 0u;
}

static void platform_uart_send(const uint8_t *data, size_t length)
{
    (void)data;
    (void)length;
    /* STM32示例：HAL_UART_Transmit_DMA(&huart1, (uint8_t *)data, length); */
}

static void platform_set_control(
    int32_t target_angle_centi_deg,
    int32_t target_gz_centi_dps,
    int16_t motorR_target_velocity,
    int16_t motorL_target_velocity,
    bool enable,
    bool laser_on
)
{
    (void)target_angle_centi_deg;
    (void)target_gz_centi_dps;
    (void)motorR_target_velocity;
    (void)motorL_target_velocity;
    (void)enable;
    (void)laser_on;

    /*
     * 将千分值转换为步进电机速度、舵机目标或电机PWM。
     * enable=false时必须立即把运动输出归零。
     */
}

static void platform_emergency_stop(void)
{
    /* 立即停止两轴并关闭激光；不要等待主循环。 */
}

static bool platform_clear_estop(void)
{
    /* 检查硬件急停、限位和故障条件；安全时才返回true。 */
    return true;
}

static void platform_read_telemetry(gimbal_telemetry_data_t *output)
{
    output->target_angle_centi_deg = 0;
    output->actual_angle_centi_deg = 0;
    output->target_gz_centi_dps = 0;
    output->actual_gz_centi_dps = 0;
    output->motorR_target_velocity = 0;
    output->motorR_actual_velocity = 0;
    output->motorL_target_velocity = 0;
    output->motorL_actual_velocity = 0;
    output->status_flags = 0u;
    output->fault_code = 0u;
}

void communication_init(void)
{
    gimbal_platform_callbacks_t callbacks;

    callbacks.millis = platform_millis;
    callbacks.uart_send = platform_uart_send;
    callbacks.set_control = platform_set_control;
    callbacks.emergency_stop = platform_emergency_stop;
    callbacks.clear_emergency_stop = platform_clear_estop;
    callbacks.read_telemetry = platform_read_telemetry;

    gimbal_comm_app_init(
        &g_comm,
        &callbacks,
        300u, /* 300 ms未收到心跳则急停 */
        50u   /* 20 Hz遥测 */
    );
}

void communication_uart_rx_callback(const uint8_t *data, size_t length)
{
    gimbal_comm_app_feed_rx(&g_comm, data, length);
}

void communication_periodic_task(void)
{
    /* 建议1～5 ms调用一次。 */
    gimbal_comm_app_tick(&g_comm);
}
