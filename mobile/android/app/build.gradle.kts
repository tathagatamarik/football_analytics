plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val appUrl: String = (project.findProperty("appUrl") as String?) ?: "https://YOUR-APP.streamlit.app/?mode=mobile"
val appName: String = (project.findProperty("appName") as String?) ?: "Video Lab"
val appId: String = (project.findProperty("appId") as String?) ?: "app.prototype.videolab"

android {
    namespace = "app.prototype.videolab"
    compileSdk = 34
    defaultConfig {
        applicationId = appId
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
        // embed=true hides the Streamlit menu and sidebar so the page looks like an app screen
        buildConfigField("String", "APP_URL", "\"" + appUrl + (if (appUrl.contains("?")) "&" else "?") + "embed=true\"")
        resValue("string", "app_name", appName)
    }
    buildFeatures { buildConfig = true }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.2")
}
