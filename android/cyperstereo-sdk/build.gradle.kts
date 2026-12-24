import java.util.Properties

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// local.properties (or environment):
//   opencv.dir  OpenCV Android SDK root (contains sdk/native/jni)   OPENCV_ANDROID_SDK
//   libusb.dir  libusb >= 1.0.23 source tree                         LIBUSB_SOURCE_DIR
val localProps = Properties().apply {
    rootProject.file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}
fun setting(key: String, env: String, default: String) =
    localProps.getProperty(key) ?: System.getenv(env) ?: default

val opencvDir = setting("opencv.dir", "OPENCV_ANDROID_SDK", rootProject.file("third_party/OpenCV-android-sdk").path)
val libusbDir = setting("libusb.dir", "LIBUSB_SOURCE_DIR", rootProject.file("third_party/libusb").path)
val ar0234HighPrecisionIsp = setting("ar0234.highPrecisionIsp", "CYPERSTEREO_AR0234_HIGH_PRECISION_ISP", "OFF")

android {
    namespace = "com.cyperstereo.sdk"
    compileSdk = 34
    ndkVersion = "26.3.11579264"

    defaultConfig {
        minSdk = 26
        consumerProguardFiles("consumer-rules.pro")
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DOpenCV_DIR=$opencvDir/sdk/native/jni",
                    "-DLIBUSB_SOURCE_DIR=$libusbDir",
                    "-DCYPERSTEREO_AR0234_HIGH_PRECISION_ISP=$ar0234HighPrecisionIsp",
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
