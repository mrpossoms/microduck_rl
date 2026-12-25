// NOTE: This code uses a lot of floating point math which is implemented in SW on the
// Uno, it may introduce latency. If it's an issue, it needs addressed in the libraries
// and the code here
#include "INA226.h" // https://github.com/RobTillaart/INA226/tree/master
#include <7semi_ADS1xx5.h> // https://github.com/7semi-solutions/7Semi-ADS1xx5-Arduino-Library/tree/main
#include <Servo.h>
 
#define ADC_CH_SERVO_TEMP (0)
#define ADC_CH_SERVO_POS (1)

#define INA_I2C_ADDR (0x40)

#define SERVO_PWM_PIN (9)
#define SERVO_CMD_LED_PIN (8)

#define CAMERA_FPS (120)
#define CAMERA_FRAME_US (1000000 / CAMERA_FPS)

// TO MEASURE
#define SERVO_ANGLE_MIN_V (0) 
#define SERVO_ANGLE_MIN_CDEG (0)
#define SERVO_ANGLE_MAX_V (0) 
#define SERVO_ANGLE_MAX_CDEG (0)

#define SERVO_ANGLE_RANGE_V (SERVO_ANGLE_MAX_V - SERVO_ANGLE_MIN_V)
#define SERVO_ANGLE_RANGE_CDEG (SERVO_ANGLE_MAX_CDEG - SERVO_ANGLE_MIN_CDEG)

// TO MEASURE
#define SERVO_TEMP_MIN_V (0) 
#define SERVO_TEMP_MIN_C (0)
#define SERVO_TEMP_MAX_V (0) 
#define SERVO_TEMP_MAX_C (0)

#define SERVO_TEMP_RANGE_V (SERVO_TEMP_MAX_V - SERVO_TEMP_MIN_V)
#define SERVO_TEMP_RANGE_C (SERVO_TEMP_MAX_C - SERVO_TEMP_MIN_C)

typedef struct
{
  struct {
    uint32_t us;
  } time;

  struct {
    int16_t  voltage_mv;    // millivolts
    uint16_t current_ma;    // milliamps
    uint16_t position_cdeg; // feedback signal position in 1/100 degrees
    uint8_t  temperature_c; // temp deg C
  } motor;
} observation_t;

typedef struct
{
  struct {
    uint32_t target_us;
  } time;

  uint16_t position_cdeg;
} command_t;

INA226 g_ina(INA_I2C_ADDR);
ADS1xx5_7semi g_adc; // default address 0x48
observation_t g_obs;
Servo g_sut; // servo under test

static inline float clamp(float a, float min, float max) { return a > min ? (a < max ? a : max) : min; }

uint16_t servo_measure_position(void)
{
  // Confirm linearity before using
  float norm = (g_adc.readCH(ADC_CH_SERVO_POS) - SERVO_ANGLE_MIN_V) / SERVO_ANGLE_RANGE_V;
  norm = clamp(norm, 0.f, 1.f);
  return (norm * SERVO_ANGLE_RANGE_CDEG) + SERVO_ANGLE_MIN_CDEG;
}

uint8_t servo_measure_temp_c(void)
{
  // Confirm linearity before using
  float norm = (g_adc.readCH(ADC_CH_SERVO_TEMP) - SERVO_TEMP_MIN_V) / SERVO_TEMP_RANGE_V;
  norm = clamp(norm, 0.f, 1.f);
  return (norm * SERVO_TEMP_RANGE_C) + SERVO_TEMP_MIN_C;
}

void servo_command_position(uint16_t pos_cdeg)
{
  const uint16_t min_us = 1000;
  const uint16_t max_us = 2000;
  const uint16_t rot_range_cdeg = 180 * (100);
  const uint16_t cdeg_per_us = rot_range_cdeg / (max_us - min_us);

  g_sut.writeMicroseconds(min_us + (pos_cdeg / cdeg_per_us));
}

void setup()
{
  Serial.begin(115200);
  Wire.begin();
  pinMode(SERVO_CMD_LED_PIN, OUTPUT);
  g_sut.attach(SERVO_PWM_PIN);

  if (!g_ina.begin()) {
    Serial.println("ERROR - INA226 connection");
    goto halt;
  }
  // Needs calibration - https://github.com/RobTillaart/INA226/blob/master/examples/INA226_calibrate/INA226_calibrate.ino
  g_ina.setMaxCurrentShunt(1, 0.002);

  if (!g_adc.begin()) {
    Serial.println("ERROR - ADS1xx5 connection");
    goto halt;
  }
  g_adc.setRefV(PGA_2_048V);

  Serial.println("READY");
  return;
  
halt:
  while(1);
}

void loop()
{
  if (g_obs.time.us > 0) {
    // Ensure we wait two camera frames before turning off the LED
    while(micros() - g_obs.time.us < (CAMERA_FRAME_US << 1));
    digitalWrite(SERVO_CMD_LED_PIN, LOW);
  }

  command_t cmd;
  if (Serial.readBytes((char*)&cmd, sizeof(cmd)) != sizeof(cmd)) {
    Serial.println("ERROR - command read failed");
    return;
  }

  while (cmd.time.target_us > micros());
  // TODO flash sync led here or set camera sync line
  servo_command_position(cmd.position_cdeg);
  g_obs.time.us = micros();
  digitalWrite(SERVO_CMD_LED_PIN, HIGH);

  g_obs.motor.current_ma = g_ina.getCurrent_mA();
  g_obs.motor.voltage_mv = g_ina.getBusVoltage_mV(),
  g_obs.motor.temperature_c = servo_measure_temp_c(),
  g_obs.motor.position_cdeg = servo_measure_position(),

  Serial.write((const char*)&g_obs, sizeof(g_obs));
}
