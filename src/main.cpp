#include <Arduino.h>

// --- Start of Neural Network Integration (TFLite Micro) ---
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model.h"

// --- Konfigurasi Model LSTM ---
const int TIME_STEPS = 10;
const int NUM_FEATURES = 8;
const int NUM_CLASSES = 4;
float feature_mins[NUM_FEATURES] = {24.685f, 36.175f, 0.01f, 0.0f, 83.4575f, 0.0f, 0.0f, 0.0f};
float feature_maxs[NUM_FEATURES] = {31.685f, 69.015f, 21.44f, 0.005f, 1143.4375f, 0.0f, 0.75f, 0.0f};
const char *tflm_class_labels[NUM_CLASSES] = {"Bad", "Excellent", "Good", "Worst"};

const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input = nullptr;
TfLiteTensor *output = nullptr;

// ESP32-C6 tidak memiliki PSRAM, gunakan static buffer di SRAM internal
const int kTensorArenaSize = 30 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

float sequence_buffer[TIME_STEPS][NUM_FEATURES];
int current_step = 0;
bool buffer_full = false;
String tflmClassificationResult = "";

// --- Konfigurasi XGBoost ---
#include "xgboost_model_micromlgen.h"
Eloquent::ML::Port::XGBClassifier xgb_classifier;
const char *xgb_class_labels[] = {"Bad", "Excellent", "Good", "Worst"};
String xgbClassificationResult = "";

// --- Kategori Data Random ---
enum AirQualityCategory
{
  Good,
  Moderate,
  Unhealthy,
  Hazardous
};

// Variabel Nilai Simulasi (Random)
float co2_val = 0.0f;
float so2_val = 0.0f, no2_val = 0.0f, co_val = 0.0f, tvoc_val = 0.0f, o3_val = 0.0f;
float pm2_5_val = 0.0f, pm10_val = 0.0f, pm1_val = 0.0f, temp_val = 0.0f, hum_val = 0.0f;

const char *categoryToString(AirQualityCategory cat)
{
  switch (cat)
  {
  case Good:
    return "Good";
  case Moderate:
    return "Moderate";
  case Unhealthy:
    return "Unhealthy";
  case Hazardous:
    return "Hazardous";
  default:
    return "Unknown";
  }
}

void generateRandomSensorData(AirQualityCategory &outCategory)
{
  int categoryIndex = random(0, 4);
  outCategory = static_cast<AirQualityCategory>(categoryIndex);

  switch (outCategory)
  {
  case Good:
    co2_val = random(34000, 60000) / 100.0f;
    co_val = random(0, 1700) / 1000.0f;
    no2_val = random(0, 210) / 10000.0f;
    pm10_val = random(0, 200) / 10000.0f;
    tvoc_val = random(0, 870) / 10000.0f;
    temp_val = random(200, 260) / 10.0f;
    hum_val = random(400, 700) / 10.0f;
    pm2_5_val = random(0, 150) / 10000.0f;
    pm1_val = random(0, 100) / 10000.0f;
    so2_val = random(0, 1000) / 10000.0f;
    o3_val = random(0, 1000) / 10000.0f;
    break;

  case Moderate:
    co2_val = random(60100, 100000) / 100.0f;
    co_val = random(1800, 8700) / 1000.0f;
    no2_val = random(220, 800) / 10000.0f;
    pm10_val = random(210, 1500) / 10000.0f;
    tvoc_val = random(880, 2610) / 10000.0f;
    temp_val = random(261, 290) / 10.0f;
    hum_val = random(701, 800) / 10.0f;
    pm2_5_val = random(0, 1000) / 10000.0f;
    pm1_val = random(0, 500) / 10000.0f;
    so2_val = random(0, 1000) / 10000.0f;
    o3_val = random(0, 1000) / 10000.0f;
    break;

  case Unhealthy:
    co2_val = random(100100, 150000) / 100.0f;
    co_val = random(8800, 10000) / 1000.0f;
    no2_val = random(900, 1700) / 10000.0f;
    pm10_val = random(1510, 1800) / 10000.0f;
    tvoc_val = random(2620, 4300) / 10000.0f;
    temp_val = random(291, 390) / 10.0f;
    hum_val = random(801, 900) / 10.0f;
    pm2_5_val = random(1000, 3000) / 10000.0f;
    pm1_val = random(500, 2000) / 10000.0f;
    so2_val = random(1000, 3000) / 10000.0f;
    o3_val = random(1000, 3000) / 10000.0f;
    break;

  case Hazardous:
    co2_val = random(150100, 500000) / 100.0f;
    co_val = random(10100, 50000) / 1000.0f;
    no2_val = random(1800, 50000) / 10000.0f;
    pm10_val = random(1810, 6000) / 10000.0f;
    tvoc_val = random(4400, 30000) / 10000.0f;
    temp_val = random(391, 450) / 10.0f;
    hum_val = random(901, 1000) / 10.0f;
    pm2_5_val = random(3000, 6000) / 10000.0f;
    pm1_val = random(2000, 4000) / 10000.0f;
    so2_val = random(3000, 6000) / 10000.0f;
    o3_val = random(3000, 6000) / 10000.0f;
    break;
  }
}

void runXGBoostPrediction()
{
  float xgb_input[] = {temp_val, hum_val, pm10_val, co_val, co2_val, no2_val, tvoc_val, o3_val};
  int class_idx = xgb_classifier.predict(xgb_input);

  if (class_idx >= 0 && class_idx < (int)(sizeof(xgb_class_labels) / sizeof(xgb_class_labels[0])))
  {
    xgbClassificationResult = String(xgb_class_labels[class_idx]);
  }
  else
  {
    xgbClassificationResult = "Error";
  }
}

void processForecasting(float new_sensor_data[])
{
  if (interpreter == nullptr || input == nullptr || output == nullptr)
  {
    tflmClassificationResult = "Model Not Ready";
    return;
  }

  for (int i = 0; i < NUM_FEATURES; i++)
  {
    sequence_buffer[current_step][i] = new_sensor_data[i];
  }

  current_step = (current_step + 1) % TIME_STEPS;

  if (!buffer_full && current_step == 0)
  {
    buffer_full = true;
  }

  if (buffer_full)
  {
    int feature_index = 0;
    for (int ts = 0; ts < TIME_STEPS; ++ts)
    {
      int buffer_idx = (current_step + ts) % TIME_STEPS;
      for (int f = 0; f < NUM_FEATURES; ++f)
      {
        float raw_val = sequence_buffer[buffer_idx][f];
        float denom = feature_maxs[f] - feature_mins[f];
        float scaled_value = (raw_val - feature_mins[f]) / (denom == 0.0f ? 1.0f : denom);

        if (scaled_value < 0.0f)
          scaled_value = 0.0f;
        if (scaled_value > 1.0f)
          scaled_value = 1.0f;

        input->data.int8[feature_index++] = (int8_t)((scaled_value * 255.0f) - 128.0f);
      }
    }

    if (interpreter->Invoke() == kTfLiteOk)
    {
      int max_index = 0;
      float max_prob = -1.0f;
      for (int i = 0; i < NUM_CLASSES; i++)
      {
        float current_prob = (output->data.int8[i] + 128.0f) / 255.0f;
        if (current_prob > max_prob)
        {
          max_prob = current_prob;
          max_index = i;
        }
      }
      tflmClassificationResult = String(tflm_class_labels[max_index]);
    }
    else
    {
      tflmClassificationResult = "Invoke Error";
    }
  }
  else
  {
    tflmClassificationResult = "Collecting Data (" + String(current_step) + "/" + String(TIME_STEPS) + ")";
  }
}

void setupForecasting()
{
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION)
  {
    Serial.printf("Model schema version %lu != supported %d!\n", model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk)
  {
    Serial.println("AllocateTensors() gagal! Coba perbesar kTensorArenaSize.");
    interpreter = nullptr;
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.println("AI Models (XGBoost & TFLite Micro) Initialized!");
}

void setup()
{
  Serial.begin(115200);
  delay(1500); // Tunggu USB Serial siap

  Serial.println("\n=== ESP32-C6 AI Model Test (Random Data Mode) ===");
  randomSeed(esp_random());
  setupForecasting();
}

void loop()
{
  AirQualityCategory randomCategory;
  generateRandomSensorData(randomCategory);

  runXGBoostPrediction();

  float latest_sensor_data[NUM_FEATURES] = {
      temp_val, hum_val, pm10_val, co_val, co2_val, no2_val, tvoc_val, o3_val};
  processForecasting(latest_sensor_data);

  Serial.println("--------------------------------------------------");
  Serial.printf("Random Category: %s\n", categoryToString(randomCategory));
  Serial.printf("Temp: %.2f C | Hum: %.2f %% | CO2: %.2f ppm\n", temp_val, hum_val, co2_val);
  Serial.printf("PM1: %.4f | PM2.5: %.4f | PM10: %.4f ug/m3\n", pm1_val, pm2_5_val, pm10_val);
  Serial.printf("SO2: %.4f | NO2: %.4f | CO: %.4f | TVOC: %.4f | O3: %.4f\n",
                so2_val, no2_val, co_val, tvoc_val, o3_val);
  Serial.printf("[Prediksi] XGBoost: %s | TFLite (LSTM): %s\n",
                xgbClassificationResult.c_str(), tflmClassificationResult.c_str());

  delay(2000);
}
