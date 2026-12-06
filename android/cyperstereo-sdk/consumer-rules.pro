# Native methods are bound by name from libcyperstereo.so.
-keepclasseswithmembernames class com.cyperstereo.sdk.CyperCamera {
    native <methods>;
}
