#include "esp_camera.h"
#include "esp_http_server.h"
#include "img_converters.h"
#include <ArduinoJson.h>

#include <WiFi.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <time.h>
const char* wifi_name = "HaiDang";
const char* password = "dang2012";

// Điền IP LAN của máy relay, cùng mạng Wi-Fi với ESP32-CAM.
const char* ANALYSIS_SERVER_URL = "http://192.168.1.10:8002/camera/analyze";
const int MORNING_CAPTURE_HOUR = 7;
const int EVENING_CAPTURE_HOUR = 19;
Preferences capturePrefs;
bool ntpConfigured = false;
unsigned long lastCaptureAttempt = 0;
const unsigned long CAPTURE_RETRY_INTERVAL = 5UL * 60UL * 1000UL;

// [MỚI] Chỉ chờ WiFi tối đa 20 giây rồi chạy tiếp, để chế độ tự động vẫn hoạt động khi mất mạng
void connectWiFi(){
    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);
    WiFi.begin(wifi_name, password);

    int cnt_endl = 0;
    unsigned long start = millis();
    Serial.print("Connecting");
    while(WiFi.status() != WL_CONNECTED && millis() - start < 20000){
        delay(500);
        Serial.print(".");
        cnt_endl++;
        if(cnt_endl%30==0){
            Serial.printf("\n");
        }
    }

    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println(WiFi.localIP());
    } else {
        Serial.println("WiFi not connected yet, will retry in loop()");
    }
}

#include <PubSubClient.h>
const char* MQTT_SERVER = "mqtt.thingsboard.cloud";
const int MQTT_PORT = 1883;
const char* ACCESS_TOKEN = "";
WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
void publishRelayState();           // định nghĩa ở phần relay bên dưới
// [MỚI] Gửi IP hiện tại của board lên ThingsBoard (client attribute "ip")
// để web tự biết địa chỉ camera http://<ip>/stream, không phải chép tay mỗi lần IP đổi
void publishDeviceIp() {
    String payload = "{\"ip\":\"" + WiFi.localIP().toString() + "\"}";
    mqttClient.publish("v1/devices/me/attributes", payload.c_str());
    Serial.print("IP sent to ThingsBoard: ");
    Serial.println(WiFi.localIP());
}
// [MỚI] Thử kết nối 1 lần rồi trả về (không lặp vô hạn như trước)
bool connectMQTT() {
    if (mqttClient.connected()) {
        return true;
    }

    Serial.print("Connecting to ThingsBoard...");

    // Access Token được sử dụng làm MQTT Username
    if (mqttClient.connect("ESP32CAM", ACCESS_TOKEN, NULL)) {
        Serial.println("Connected!");
        mqttClient.subscribe(
            "v1/devices/me/rpc/request/+"
        );
        publishRelayState();        // báo trạng thái relay hiện tại lên dashboard
        publishDeviceIp();          // [MỚI] báo IP mới (mỗi lần nối lại IP có thể đổi)
        return true;
    }

    Serial.print("Failed, state = ");
    Serial.println(mqttClient.state());
    return false;
}

// [MỚI] Giữ kết nối WiFi/MQTT mà không chặn loop(): mất mạng thì phần tự động vẫn chạy
unsigned long lastWifiRetry = 0;
unsigned long lastMqttRetry = 0;
void maintainConnection() {
    unsigned long now = millis();

    if (WiFi.status() != WL_CONNECTED) {
        if (now - lastWifiRetry >= 10000) {
            lastWifiRetry = now;
            Serial.println("WiFi lost, reconnecting...");
            WiFi.reconnect();
        }
        return;
    }

    if (!ntpConfigured) {
        configTzTime("ICT-7", "pool.ntp.org", "time.google.com");
        ntpConfigured = true;
        Serial.println("NTP time configured (Vietnam UTC+7).");
    }

    if (!mqttClient.connected() && now - lastMqttRetry >= 10000) {
        lastMqttRetry = now;
        connectMQTT();
    }
}

#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5

#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
bool initCamera() {

    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;

    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;

    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;

    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;

    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;

    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    // [SỬA] chỉ dùng PSRAM khi board thật sự nhận được PSRAM
    if (psramFound()) {
        config.fb_count = 2;
        config.fb_location = CAMERA_FB_IN_PSRAM;
        config.grab_mode = CAMERA_GRAB_LATEST;
    } else {
        Serial.println("PSRAM not found -> frame buffer in DRAM");
        config.fb_count = 1;
        config.fb_location = CAMERA_FB_IN_DRAM;
        config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    }

    esp_err_t err = esp_camera_init(&config);

    if (err != ESP_OK) {
        Serial.printf(
            "Camera initialization failed: 0x%x\n",
            err
        );
        return false;
    }

    Serial.println("Camera initialized!");

    return true;
}

static const char* STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=123456789000000000000987654321";

static const char* STREAM_BOUNDARY =
    "\r\n--123456789000000000000987654321\r\n";

static const char* STREAM_PART =
    "Content-Type: image/jpeg\r\n"
    "Content-Length: %u\r\n\r\n";
// Camera stream handler
static esp_err_t streamHandler(httpd_req_t* req) {
    camera_fb_t* fb = NULL;
    esp_err_t res = ESP_OK;
    char partBuffer[64];
    res = httpd_resp_set_type(
        req,
        STREAM_CONTENT_TYPE
    );
    if (res != ESP_OK) {
        return res;
    }
    while (true) {
        fb = esp_camera_fb_get();
        if (!fb) {
            Serial.println("Camera capture failed");
            res = ESP_FAIL;
            break;
        }
        // Frame buffer already contains JPEG
        if (fb->format != PIXFORMAT_JPEG) {
            uint8_t* jpgBuffer = NULL;
            size_t jpgLength = 0;
            bool converted = frame2jpg(
                fb,
                80,
                &jpgBuffer,
                &jpgLength
            );
            esp_camera_fb_return(fb);
            fb = NULL;
            if (!converted) {
                res = ESP_FAIL;
                break;
            }
            res = httpd_resp_send_chunk(
                req,
                STREAM_BOUNDARY,
                strlen(STREAM_BOUNDARY)
            );
            if (res == ESP_OK) {
                snprintf(
                    partBuffer,
                    sizeof(partBuffer),
                    STREAM_PART,
                    (unsigned int)jpgLength
                );
                res = httpd_resp_send_chunk(
                    req,
                    partBuffer,
                    strlen(partBuffer)
                );
            }
            if (res == ESP_OK) {
                res = httpd_resp_send_chunk(
                    req,
                    (const char*)jpgBuffer,
                    jpgLength
                );
            }

            free(jpgBuffer);
        } else {
            res = httpd_resp_send_chunk(
                req,
                STREAM_BOUNDARY,
                strlen(STREAM_BOUNDARY)
            );
            if (res == ESP_OK) {
                snprintf(
                    partBuffer,
                    sizeof(partBuffer),
                    STREAM_PART,
                    (unsigned int)fb->len
                );
                res = httpd_resp_send_chunk(
                    req,
                    partBuffer,
                    strlen(partBuffer)
                );
            }
            if (res == ESP_OK) {
                res = httpd_resp_send_chunk(
                    req,
                    (const char*)fb->buf,
                    fb->len
                );
            }
            esp_camera_fb_return(fb);
            fb = NULL;
        }
        if (res != ESP_OK) {
            break;
        }
    }
    if (fb) {
        esp_camera_fb_return(fb);
    }
    return res;
}

static esp_err_t captureHandler(httpd_req_t* req) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera capture failed");
        return ESP_FAIL;
    }

    esp_err_t res = ESP_OK;
    if (fb->format == PIXFORMAT_JPEG) {
        httpd_resp_set_type(req, "image/jpeg");
        res = httpd_resp_send(req, (const char*)fb->buf, fb->len);
    } else {
        uint8_t* jpgBuffer = NULL;
        size_t jpgLength = 0;
        if (frame2jpg(fb, 80, &jpgBuffer, &jpgLength)) {
            httpd_resp_set_type(req, "image/jpeg");
            res = httpd_resp_send(req, (const char*)jpgBuffer, jpgLength);
            free(jpgBuffer);
        } else {
            httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "JPEG conversion failed");
            res = ESP_FAIL;
        }
    }

    esp_camera_fb_return(fb);
    return res;
}

// Root page
static esp_err_t indexHandler(httpd_req_t* req) {
    const char* html =
        "<html><body>"
        "<h2>CAMERA</h2>"
        "<img src='/stream' width='100%'>"
        "</body></html>";
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(
        req,
        html,
        HTTPD_RESP_USE_STRLEN
    );
}
// Start HTTP server
void startCameraServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;
    httpd_handle_t server = NULL;
    if (httpd_start(&server, &config) == ESP_OK) {
        httpd_uri_t indexUri = {
            .uri = "/",
            .method = HTTP_GET,
            .handler = indexHandler,
            .user_ctx = NULL
        };
        httpd_uri_t streamUri = {
            .uri = "/stream",
            .method = HTTP_GET,
            .handler = streamHandler,
            .user_ctx = NULL
        };
        httpd_uri_t captureUri = {
            .uri = "/capture",
            .method = HTTP_GET,
            .handler = captureHandler,
            .user_ctx = NULL
        };
        httpd_register_uri_handler(
            server,
            &indexUri
        );
        httpd_register_uri_handler(
            server,
            &streamUri
        );
        httpd_register_uri_handler(
            server,
            &captureUri
        );
        Serial.println("HTTP Camera Server started!");
    }
}

bool sendCaptureToAI(const char* slot) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[AI] WiFi unavailable; capture will be retried.");
        return false;
    }

    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("[AI] Camera capture failed.");
        return false;
    }

    uint8_t* convertedJpg = NULL;
    size_t convertedLength = 0;
    uint8_t* imageData = fb->buf;
    size_t imageLength = fb->len;
    if (fb->format != PIXFORMAT_JPEG) {
        if (!frame2jpg(fb, 80, &convertedJpg, &convertedLength)) {
            esp_camera_fb_return(fb);
            Serial.println("[AI] JPEG conversion failed.");
            return false;
        }
        imageData = convertedJpg;
        imageLength = convertedLength;
    }

    String endpoint = String(ANALYSIS_SERVER_URL) + "?slot=" + slot;
    HTTPClient http;
    http.setTimeout(15000);
    if (!http.begin(endpoint)) {
        if (convertedJpg) free(convertedJpg);
        esp_camera_fb_return(fb);
        Serial.println("[AI] Could not initialize analysis endpoint.");
        return false;
    }

    http.addHeader("Content-Type", "image/jpeg");
    int status = http.POST(imageData, imageLength);
    if (status > 0) {
        Serial.printf("[AI] Analysis response HTTP %d for %s capture.\n", status, slot);
        if (status >= 200 && status < 300) {
            Serial.println(http.getString());
        }
    } else {
        Serial.printf("[AI] Upload failed: %s\n", http.errorToString(status).c_str());
    }
    http.end();

    if (convertedJpg) free(convertedJpg);
    esp_camera_fb_return(fb);
    return status >= 200 && status < 300;
}

void checkScheduledCapture() {
    static unsigned long lastScheduleCheck = 0;
    unsigned long nowMs = millis();
    if (nowMs - lastScheduleCheck < 30000) return;
    lastScheduleCheck = nowMs;

    if (WiFi.status() != WL_CONNECTED) return;

    struct tm localTime;
    if (!getLocalTime(&localTime, 20)) return;

    uint32_t dateKey = (localTime.tm_year + 1900) * 10000UL
                     + (localTime.tm_mon + 1) * 100UL
                     + localTime.tm_mday;
    const char* slot = NULL;
    const char* preferenceKey = NULL;

    if (localTime.tm_hour == MORNING_CAPTURE_HOUR) {
        slot = "morning";
        preferenceKey = "morning";
    } else if (localTime.tm_hour == EVENING_CAPTURE_HOUR) {
        slot = "evening";
        preferenceKey = "evening";
    }
    if (!slot || capturePrefs.getUInt(preferenceKey, 0) == dateKey) return;

    if (lastCaptureAttempt != 0 &&
        nowMs - lastCaptureAttempt < CAPTURE_RETRY_INTERVAL) return;
    lastCaptureAttempt = nowMs;
    if (sendCaptureToAI(slot)) {
        capturePrefs.putUInt(preferenceKey, dateKey);
        Serial.printf("[AI] %s image saved for %04d-%02d-%02d.\n",
                      slot, localTime.tm_year + 1900,
                      localTime.tm_mon + 1, localTime.tm_mday);
    }
}

// GPIO16 là chân CS của PSRAM trên ESP32-CAM. Code này dùng camera + PSRAM
// (CAMERA_FB_IN_PSRAM) nên KHÔNG được dùng GPIO16 làm relay.
// Quạt -> GPIO 12, máy bơm -> GPIO 2.
#define RELAY_FAN 12    // GPIO12 phải ở mức LOW lúc cấp nguồn/reset, nếu bị kéo HIGH thì board không khởi động
#define RELAY_PUMP 2    // GPIO2 phải ở mức LOW hoặc thả nổi lúc nạp code
// Relay kích mức HIGH. Nếu module của bạn kích mức LOW thì đảo 2 dòng dưới.
#define RELAY_ON HIGH
#define RELAY_OFF LOW

bool fanState = false;
bool pumpState = false;

// [MỚI] true  = board tự bật/tắt quạt, bơm theo cảm biến
//       false = chỉ bật/tắt theo công tắc trên dashboard
bool autoMode = true;

// [MỚI] Mốc thời gian bật/tắt gần nhất (ms), dùng cho giới hạn thời gian chạy và thời gian nghỉ
unsigned long fanOnSince = 0;
unsigned long fanOffSince = 0;      // 0 = chưa tắt lần nào
unsigned long pumpOnSince = 0;
unsigned long pumpOffSince = 0;     // 0 = chưa tắt lần nào

void setFan(bool on) {
    if (on != fanState) {
        if (on) fanOnSince = millis();
        else    fanOffSince = millis();
    }
    fanState = on;
    digitalWrite(RELAY_FAN, on ? RELAY_ON : RELAY_OFF);
    Serial.println(on ? "Fan ON" : "Fan OFF");
}

void setPump(bool on) {
    if (on != pumpState) {
        if (on) pumpOnSince = millis();
        else    pumpOffSince = millis();
    }
    pumpState = on;
    digitalWrite(RELAY_PUMP, on ? RELAY_ON : RELAY_OFF);
    Serial.println(on ? "Pump ON" : "Pump OFF");
}

void initRelays() {
    pinMode(RELAY_FAN, OUTPUT);
    pinMode(RELAY_PUMP, OUTPUT);
    // Mặc định tắt cả hai relay
    digitalWrite(RELAY_FAN, RELAY_OFF);
    digitalWrite(RELAY_PUMP, RELAY_OFF);
    Serial.println("Relays initialized!");
}

// Gửi trạng thái relay + chế độ lên client attributes (fan, pump, auto)
void publishRelayState() {
    String payload = "{\"fan\":";
    payload += fanState ? "true" : "false";
    payload += ",\"pump\":";
    payload += pumpState ? "true" : "false";
    payload += ",\"auto\":";
    payload += autoMode ? "true" : "false";
    payload += "}";
    mqttClient.publish("v1/devices/me/attributes", payload.c_str());
}

// params có thể là true/false, 1/0, "true"/"on", hoặc {"value": ...}
bool paramsToBool(JsonVariantConst p) {
    if (p.is<JsonObjectConst>()) p = p["value"];
    if (p.is<bool>()) return p.as<bool>();
    if (p.is<const char*>()) {
        String s = p.as<const char*>();
        s.toLowerCase();
        return s == "true" || s == "on" || s == "1";
    }
    return p.as<float>() != 0;
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
    Serial.println("RPC command received!");

    // Lấy requestId ở cuối topic: v1/devices/me/rpc/request/<id>
    // (copy ra trước vì publish() dùng chung buffer với topic)
    String topicStr = String(topic);
    String requestId = topicStr.substring(topicStr.lastIndexOf('/') + 1);

    // Chuyển payload thành JSON
    JsonDocument doc;
    DeserializationError error =
        deserializeJson(doc, (const char*)payload, length);
    if (error) {
        Serial.println("Invalid JSON!");
        return;
    }
    String method = doc["method"] | "";
    if (method.length() == 0) {
        return;
    }
    bool value = paramsToBool(doc["params"]);
    Serial.printf("method = %s\n", method.c_str());

    String response;
    bool changed = false;

    // Điều khiển quạt bằng tay -> tự chuyển sang chế độ thủ công
    if (method == "setFan") {
        if (autoMode) {
            autoMode = false;
            Serial.println("Auto mode OFF (manual command)");
        }
        setFan(value);
        response = fanState ? "true" : "false";
        changed = true;
    }
    // Điều khiển máy bơm bằng tay -> tự chuyển sang chế độ thủ công
    else if (method == "setPump") {
        if (autoMode) {
            autoMode = false;
            Serial.println("Auto mode OFF (manual command)");
        }
        setPump(value);
        response = pumpState ? "true" : "false";
        changed = true;
    }
    // [MỚI] Bật/tắt chế độ tự động
    else if (method == "setAuto") {
        autoMode = value;
        Serial.println(autoMode ? "Auto mode ON" : "Auto mode OFF");
        response = autoMode ? "true" : "false";
        changed = true;
    }
    // Dashboard hỏi trạng thái hiện tại
    else if (method == "getFan") {
        response = fanState ? "true" : "false";
    }
    else if (method == "getPump") {
        response = pumpState ? "true" : "false";
    }
    else if (method == "getAuto") {
        response = autoMode ? "true" : "false";
    }
    else {
        response = "{\"error\":\"unknown method\"}";
    }

    // Trả lời RPC, không có thì công tắc trên dashboard báo timeout
    String responseTopic = "v1/devices/me/rpc/response/" + requestId;
    mqttClient.publish(responseTopic.c_str(), response.c_str());

    if (changed) {
        publishRelayState();
    }
}


#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <DHT.h>
// DHT22
#define DHT_PIN 14
#define DHT_TYPE DHT22

// I2C - ADS1115
#define SDA_PIN 13
#define SCL_PIN 15

// ADS1115 channels
#define LIGHT_CHANNEL 0  // A0
#define MQ135_CHANNEL 1  // A1
#define SOIL_CHANNEL 2   // A2

// Objects
DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_ADS1115 ads;
bool adsReady = false;   // [MỚI] true nếu tìm thấy ADS1115; false thì bỏ qua phần đọc analog

// ThingsBoard telemetry topic
const char* TB_TOPIC = "v1/devices/me/telemetry";

// ================= HIỆU CHUẨN (đo thực tế rồi sửa các số này) =================

// Độ ẩm đất: điện áp (V) lúc KHÔ hoàn toàn và lúc ƯỚT hoàn toàn
const float SOIL_VOLT_DRY = 2.80;   // TODO: đo khi để cảm biến ngoài không khí  -> 0 %
const float SOIL_VOLT_WET = 1.20;   // TODO: đo khi nhúng cảm biến vào nước      -> 100 %

// Ánh sáng: điện áp (V) lúc TỐI hoàn toàn và lúc SÁNG nhất
const float LIGHT_VOLT_DARK   = 3.20;   // TODO: đo khi che kín cảm biến          -> 0 %
const float LIGHT_VOLT_BRIGHT = 0.10;   // TODO: đo khi rọi đèn pin sát cảm biến  -> 100 %

// MQ135: quy đổi sang ppm CO2 tương đương (ƯỚC LƯỢNG, không phải máy đo chuẩn)
const float MQ135_SUPPLY_VOLT    = 3.30;    // điện áp cấp cho MQ135 (theo sơ đồ là 3.3V)
const float MQ135_CLEAN_AIR_VOLT = 2.20;    // TODO: điện áp AO khi không khí trong lành, sau khi sấy >= 5 phút
const float MQ135_CLEAN_AIR_PPM  = 420.0;   // nồng độ CO2 ngoài trời
const float MQ135_MAX_PPM        = 5000.0;  // chặn trên cho giá trị ước lượng

// Lọc nhiễu: mỗi lần đo lấy trung bình nhiều mẫu ADC
const int ADC_SAMPLES = 8;

// ================= NGƯỠNG TỰ ĐỘNG (bật và tắt lệch nhau để relay không đóng cắt liên tục) =================

// Máy bơm theo độ ẩm đất
const float SOIL_ON_PERCENT  = 30.0;    // đất khô dưới 30 %  -> bật bơm
const float SOIL_OFF_PERCENT = 60.0;    // đủ ẩm từ 60 %      -> tắt bơm
const float SOIL_FORCE_OFF_PERCENT = 80.0;  // đạt 80 % -> cưỡng chế tắt bơm, kể cả chế độ thủ công

// Quạt theo nhiệt độ, độ ẩm không khí, chất lượng không khí
const float TEMP_ON_C  = 30.0;
const float TEMP_OFF_C = 29.0;
const float HUMID_ON_PERCENT  = 85.0;
const float HUMID_OFF_PERCENT = 75.0;
const float AIR_ON_PPM  = 1000.0;
const float AIR_OFF_PPM = 850.0;   // không khí dưới 850 ppm mới coi là sạch để tắt quạt

// An toàn phần cứng (chỉ áp dụng ở chế độ tự động)
const unsigned long PUMP_MIN_OFFTIME = 10UL * 60UL * 1000UL;    // nghỉ ít nhất 10 phút mới bơm lại
const unsigned long FAN_MAX_RUNTIME  = 15UL * 60UL * 1000UL;    // quạt chạy tối đa 15 phút
const unsigned long MQ135_WARMUP_MS  = 3UL * 60UL * 1000UL;     // 3 phút đầu MQ135 chưa ổn định -> chưa dùng để bật quạt

// ================= GIÁ TRỊ CẢM BIẾN MỚI NHẤT =================

float temperature = NAN;
float humidity = NAN;
bool dhtValid = false;

int16_t lightADC = 0;
int16_t mq135ADC = 0;
int16_t soilADC = 0;

float lightVoltage = 0;
float mq135Voltage = 0;
float soilVoltage = 0;

float soilPercent = 0;      // 0-100 %, 100 = ướt nhất
float lightPercent = 0;     // 0-100 %, 100 = sáng nhất
float airPpm = 0;           // ppm CO2 tương đương (ước lượng)

// ================= CHUẨN HÓA DỮ LIỆU =================

// Đổi điện áp sang % theo 2 điểm hiệu chuẩn, tự kẹp trong 0-100
float voltsToPercent(float v, float voltAt0, float voltAt100) {
    float percent = (v - voltAt0) * 100.0 / (voltAt100 - voltAt0);
    if (percent < 0) percent = 0;
    if (percent > 100) percent = 100;
    return percent;
}

// Đổi điện áp MQ135 sang ppm theo đường cong CO2 của MQ135:
//   ppm = ppm_sạch * (Rs / Rs_sạch)^-2.769 ,  Rs tỉ lệ với (Vcc - V) / V
float mq135ToPpm(float v) {
    if (v < 0.01) v = 0.01;
    if (v > MQ135_SUPPLY_VOLT - 0.01) v = MQ135_SUPPLY_VOLT - 0.01;

    float rs      = (MQ135_SUPPLY_VOLT - v) / v;
    float rsClean = (MQ135_SUPPLY_VOLT - MQ135_CLEAN_AIR_VOLT) / MQ135_CLEAN_AIR_VOLT;
    float ppm = MQ135_CLEAN_AIR_PPM * pow(rs / rsClean, -2.769);

    if (ppm > MQ135_MAX_PPM) ppm = MQ135_MAX_PPM;
    return ppm;
}

// ================= TỰ ĐỘNG BẬT/TẮT =================

// Trả về true nếu có relay đổi trạng thái
bool autoControl() {
    unsigned long now = millis();
    bool changed = false;

    // ---- MÁY BƠM ---- (cần cảm biến đất, nên chỉ chạy khi ADS1115 hoạt động)
    if (adsReady) {
        if (!pumpState) {
            bool cooldownDone = (pumpOffSince == 0) ||
                                (now - pumpOffSince >= PUMP_MIN_OFFTIME);
            if (soilPercent < SOIL_ON_PERCENT && cooldownDone) {
                Serial.println(">>> BOM: BAT (dat kho)");
                setPump(true);
                changed = true;
            }
        } else {
            // Bơm chỉ tắt khi đủ ẩm (không còn giới hạn thời gian chạy).
            // Mốc cưỡng chế 80 % xử lý riêng ở loop() để áp dụng cả chế độ thủ công.
            if (soilPercent >= SOIL_OFF_PERCENT) {
                Serial.println(">>> BOM: TAT (du am)");
                setPump(false);
                changed = true;
            }
        }
    }

    // ---- QUẠT ---- (nhiệt độ/độ ẩm dùng DHT22, vẫn chạy khi ADS lỗi;
    //                 chỉ tiêu chí không khí mới cần ADS)
    bool airReady = adsReady && (now >= MQ135_WARMUP_MS);

    if (!fanState) {
        bool tooHot   = dhtValid && (temperature > TEMP_ON_C);
        bool tooHumid = dhtValid && (humidity > HUMID_ON_PERCENT);
        bool badAir   = airReady && (airPpm > AIR_ON_PPM);
        if (tooHot || tooHumid || badAir) {
            Serial.println(tooHot ? ">>> QUAT: BAT (nong)"
                         : tooHumid ? ">>> QUAT: BAT (am cao)"
                         : ">>> QUAT: BAT (khong khi xau)");
            setFan(true);
            changed = true;
        }
    } else {
        // DHT22 đọc lỗi thì chưa coi là an toàn, quạt chạy tiếp tới khi hết thời gian tối đa
        bool safeNow = dhtValid &&
                       (temperature < TEMP_OFF_C) &&
                       (humidity < HUMID_OFF_PERCENT) &&
                       (!airReady || airPpm < AIR_OFF_PPM);
        bool maxTimeReached = (now - fanOnSince >= FAN_MAX_RUNTIME);
        if (safeNow || maxTimeReached) {
            Serial.println(safeNow
                ? ">>> QUAT: TAT (da an toan)"
                : ">>> QUAT: TAT (qua thoi gian toi da)");
            setFan(false);
            changed = true;
        }
    }

    return changed;
}

// ================= ĐỌC CẢM BIẾN =================

// Lấy trung bình ADC_SAMPLES mẫu của 1 kênh ADS1115, trả về điện áp (V)
float readAdsAverage(uint8_t channel, int16_t* adcOut) {
    long sum = 0;
    for (int i = 0; i < ADC_SAMPLES; i++) {
        sum += ads.readADC_SingleEnded(channel);
    }
    int16_t average = sum / ADC_SAMPLES;
    if (average < 0) average = 0;       // nhiễu quanh 0 V có thể ra số âm
    *adcOut = average;
    return ads.computeVolts(average);
}

void readSensors() {
    // DHT22: bỏ giá trị lỗi hoặc ngoài dải đo của cảm biến
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    dhtValid = !isnan(t) && !isnan(h) &&
               t > -40 && t < 80 && h >= 0 && h <= 100;
    if (dhtValid) {
        temperature = t;
        humidity = h;
    }

    // ADS1115 (chỉ đọc khi tìm thấy; lỗi thì giữ nguyên giá trị cũ, bỏ qua)
    if (adsReady) {
        lightVoltage = readAdsAverage(LIGHT_CHANNEL, &lightADC);
        mq135Voltage = readAdsAverage(MQ135_CHANNEL, &mq135ADC);
        soilVoltage  = readAdsAverage(SOIL_CHANNEL, &soilADC);

        // Chuẩn hóa
        soilPercent  = voltsToPercent(soilVoltage, SOIL_VOLT_DRY, SOIL_VOLT_WET);
        lightPercent = voltsToPercent(lightVoltage, LIGHT_VOLT_DARK, LIGHT_VOLT_BRIGHT);
        airPpm       = mq135ToPpm(mq135Voltage);
    }
}

// ================= GỬI TELEMETRY =================

void sendTelemetry() {

    // ================= CREATE JSON PAYLOAD =================

    String payload = "{";

    // DHT22 (chỉ gửi khi đọc hợp lệ)
    if (dhtValid) {
        payload += "\"temperature\":" + String(temperature, 1);
        payload += ",\"humidity\":" + String(humidity, 1);
        payload += ",";
    }

    // Giá trị đã chuẩn hóa -> dùng các key này cho widget
    payload += "\"soil_moisture\":" + String(soilPercent, 1);
    payload += ",\"light\":" + String(lightPercent, 1);
    payload += ",\"air_quality\":" + String(airPpm, 0);

    // Điện áp thô, để xem khi hiệu chuẩn
    payload += ",\"soil_voltage\":" + String(soilVoltage, 3);
    payload += ",\"light_voltage\":" + String(lightVoltage, 3);
    payload += ",\"mq135_voltage\":" + String(mq135Voltage, 3);

    // ADC thô (giữ lại cho các widget cũ)
    payload += ",\"soil_adc\":" + String(soilADC);
    payload += ",\"light_adc\":" + String(lightADC);
    payload += ",\"mq135_adc\":" + String(mq135ADC);

    // [MỚI] IP camera: gửi kèm mỗi lần telemetry để web luôn biết địa chỉ http://<ip>/stream
    if (WiFi.status() == WL_CONNECTED) {
        payload += ",\"ip\":\"" + WiFi.localIP().toString() + "\"";
    }

    // Trạng thái relay + chế độ
    payload += ",\"fan\":";
    payload += fanState ? "true" : "false";
    payload += ",\"pump\":";
    payload += pumpState ? "true" : "false";
    payload += ",\"auto\":";
    payload += autoMode ? "true" : "false";

    payload += "}";


    // ================= DISPLAY SERIAL LOG =================

    Serial.println("\n========== SENSOR DATA ==========");

    // DHT22
    Serial.println("[DHT22]");

    if (!dhtValid) {

        Serial.println("ERROR: Cannot read DHT22");

    } else {

        Serial.printf("Temperature: %.1f *C\n", temperature);
        Serial.printf("Humidity: %.1f %%\n", humidity);
    }


    // Light sensor
    Serial.println("\n[LIGHT SENSOR]");

    Serial.printf("Voltage: %.3f V\n", lightVoltage);
    Serial.printf("Light: %.1f %%\n", lightPercent);


    // MQ135
    Serial.println("\n[MQ135]");

    Serial.printf("Voltage: %.3f V\n", mq135Voltage);
    Serial.printf("Air quality: %.0f ppm (estimate)\n", airPpm);


    // Soil moisture
    Serial.println("\n[SOIL MOISTURE]");

    Serial.printf("Voltage: %.3f V\n", soilVoltage);
    Serial.printf("Soil moisture: %.1f %%\n", soilPercent);


    // Trạng thái
    Serial.printf(
        "\nMode: %s | Fan: %s | Pump: %s\n",
        autoMode ? "AUTO" : "MANUAL",
        fanState ? "ON" : "OFF",
        pumpState ? "ON" : "OFF"
    );

    Serial.printf(
        "WiFi: %s\n",
        WiFi.status() == WL_CONNECTED
            ? "CONNECTED"
            : "DISCONNECTED"
    );

    Serial.println("\nJSON:");
    Serial.println(payload);


    // ================= SEND TO THINGSBOARD =================

    if (WiFi.status() == WL_CONNECTED &&
        mqttClient.connected()) {

        bool success = mqttClient.publish(
            TB_TOPIC,
            payload.c_str()
        );

        if (success) {
            Serial.println(
                "[THINGSBOARD] Telemetry sent successfully."
            );
        } else {
            Serial.println(
                "[THINGSBOARD] Failed to send telemetry."
            );
        }

    } else {

        Serial.println(
            "[THINGSBOARD] Not connected. Telemetry not sent."
        );
    }

    Serial.println("=================================");
}


void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200);
    capturePrefs.begin("cam-capture", false);

    // Tắt relay trước tiên, để relay không bị thả nổi nếu ADS1115 lỗi
    initRelays();

    dht.begin();

    // Initialize I2C
    Wire.begin(SDA_PIN, SCL_PIN);

    // Initialize ADS1115
    // [MỚI] Không treo board nếu ADS lỗi: đặt cờ adsReady rồi chạy tiếp,
    // phần đọc analog và tự động theo đất/ánh sáng/khí sẽ tự bỏ qua.
    adsReady = ads.begin(0x48);
    if (adsReady) {
        ads.setGain(GAIN_ONE);   // thang đo +-4.096 V
        Serial.println("ADS1115 initialized!");
    } else {
        Serial.println("ERROR: ADS1115 not found! Bo qua phan doc analog.");
    }

  connectWiFi();

  if (initCamera()) {
    startCameraServer();
    // [MỚI] In địa chỉ camera ra Serial để tiện kiểm tra
    if (WiFi.status() == WL_CONNECTED) {
      Serial.print("Camera Stream Ready! Go to: http://");
      Serial.print(WiFi.localIP());
      Serial.println("/stream");
      Serial.print("Camera capture endpoint: http://");
      Serial.print(WiFi.localIP());
      Serial.println("/capture");
    }
  }

  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);   // nhận lệnh RPC từ ThingsBoard
  mqttClient.setBufferSize(1024);         // payload telemetry giờ dài hơn 256 byte mặc định
  mqttClient.setSocketTimeout(5);         // [MỚI] không để MQTT treo lâu khi mất internet
  if (WiFi.status() == WL_CONNECTED) {
    connectMQTT();
  }
}

unsigned long lastSend = 0;
const unsigned long SEND_INTERVAL = 5000; // Chu kì đọc cảm biến + gửi dữ liệu
void loop() {
  maintainConnection();
  mqttClient.loop();
  checkScheduledCapture();

  if(millis() - lastSend >= SEND_INTERVAL){
    lastSend = millis();

    readSensors();

    // [MỚI] An toàn: đất đạt 80 % thì cưỡng chế tắt bơm, kể cả đang ở chế độ thủ công
    // (chỉ áp dụng khi ADS1115 hoạt động, vì cần số đọc độ ẩm đất)
    if (adsReady && pumpState && soilPercent >= SOIL_FORCE_OFF_PERCENT) {
      Serial.println(">>> BOM: TAT (cuong che - dat qua uot 80%)");
      setPump(false);
      publishRelayState();
    }

    // [MỚI] Tự động bật/tắt, chạy cả khi mất mạng.
    // ADS1115 lỗi: quạt vẫn tự chạy theo nhiệt độ/độ ẩm DHT22;
    // chỉ phần bơm (theo đất) và không khí (MQ135) mới bị bỏ qua.
    if (autoMode && autoControl()) {
      publishRelayState();
    }

    sendTelemetry();
  }

  delay(10);
}
