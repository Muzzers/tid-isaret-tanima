plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "tr.edu.erciyes.tid_app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    androidResources {
        noCompress += listOf("tflite")  // openFd + bellege esleme icin sikistirilmamali
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "tr.edu.erciyes.tid_app.deneme"  // asil uygulamanin yanina kurulur
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    buildTypes {
        release {
            // Magazaya cikmayacagi icin hata ayiklama anahtariyla imzalanir; telefona elle kurulur.
            signingConfig = signingConfigs.getByName("debug")
            // R8 kucultmesi MediaPipe'in protobuf alan adlarini degistiriyor ve uygulama
            // acilista "Field platform_ not found" hatasiyla cokuyor; bu yuzden kapali.
            isMinifyEnabled = false
            isShrinkResources = false
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    // Python tarafindaki mediapipe 1.1.1 ile ayni surum (egitim-telefon paritesi, PLAN.md P-01)
    implementation("com.google.mediapipe:tasks-vision:1.1.1")
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    val camerax = "1.6.2"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
}

flutter {
    source = "../.."
}
