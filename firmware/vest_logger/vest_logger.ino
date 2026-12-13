// Football vest logger: ESP32-S3 DevKitC-1 + Quectel L76K GNSS + MPU-6050 IMU + microSD.
// Writes one CSV per session in the format read by connectors/protocols.read_log_csv:
//   t_ms,lat,lon,speed_kmh,fix,sats,ax,ay,az,gx,gy,gz   (acc in g, gyro in deg/s), 100 rows per second.
// STARTING POINT, NOT YET TESTED ON HARDWARE. Check the pins against your wiring before flashing.
//
// Libraries (Arduino Library Manager): TinyGPSPlus, Adafruit MPU6050, Adafruit Unified Sensor. Board: "ESP32S3 Dev Module".
// Wiring (change below if different):
//   L76K TX -> GPIO18 (ESP RX1), L76K RX -> GPIO17 (ESP TX1), VCC 3.3 V, GND
//   MPU-6050 SDA -> GPIO8, SCL -> GPIO9, VCC 3.3 V, GND
//   microSD (SPI): CS GPIO10, MOSI GPIO11, SCK GPIO12, MISO GPIO13, VCC 3.3 V, GND
// The L76K reports 1 position per second by default, so lat / lon / speed repeat between fixes. The app works at
// 1 Hz for distance and speed; upgrade to a 10 Hz module (u-blox MAX-M10S) for sprint and acceleration counts.

#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <TinyGPSPlus.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#define GPS_RX 18
#define GPS_TX 17
#define SD_CS 10
#define LOG_HZ 100

TinyGPSPlus gps;
Adafruit_MPU6050 mpu;
File logFile;
uint32_t nextSample = 0;
uint32_t rowsSinceFlush = 0;

void openNewLog() {
  char name[24];
  for (int i = 1; i < 1000; i++) {
    snprintf(name, sizeof(name), "/S%03d.CSV", i);
    if (!SD.exists(name)) break;
  }
  logFile = SD.open(name, FILE_WRITE);
  logFile.println("t_ms,lat,lon,speed_kmh,fix,sats,ax,ay,az,gx,gy,gz");
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);
  Wire.begin(8, 9);
  if (!mpu.begin()) { Serial.println("MPU-6050 not found"); }
  mpu.setAccelerometerRange(MPU6050_RANGE_16_G);
  mpu.setGyroRange(MPU6050_RANGE_2000_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  SPI.begin(12, 13, 11, SD_CS);
  if (!SD.begin(SD_CS)) { Serial.println("SD card not found"); }
  openNewLog();
}

void loop() {
  while (Serial1.available()) gps.encode(Serial1.read());
  uint32_t now = millis();
  if (now < nextSample) return;
  nextSample = now + 1000 / LOG_HZ;

  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);
  const float G = 9.80665f, RAD2DEG = 57.29578f;
  bool fix = gps.location.isValid() && gps.location.age() < 2000;
  char row[160];
  snprintf(row, sizeof(row), "%lu,%.7f,%.7f,%.2f,%d,%d,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f",
           (unsigned long)now, fix ? gps.location.lat() : 0.0, fix ? gps.location.lng() : 0.0,
           gps.speed.isValid() ? gps.speed.kmph() : 0.0, fix ? 1 : 0, (int)gps.satellites.value(),
           a.acceleration.x / G, a.acceleration.y / G, a.acceleration.z / G,
           g.gyro.x * RAD2DEG, g.gyro.y * RAD2DEG, g.gyro.z * RAD2DEG);
  logFile.println(row);
  if (++rowsSinceFlush >= LOG_HZ) { logFile.flush(); rowsSinceFlush = 0; }  // at most 1 s lost on power cut
}
