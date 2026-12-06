package com.cyperstereo.view

import android.hardware.usb.UsbDeviceConnection
import com.cyperstereo.sdk.CyperCamera

/**
 * The open camera outlives MainActivity while RecordingService records, so it
 * is owned by the process, not by the activity. Main thread only.
 */
object CameraHolder {
    var camera: CyperCamera? = null
        private set
    var deviceName: String? = null
        private set
    private var connection: UsbDeviceConnection? = null

    fun set(camera: CyperCamera, connection: UsbDeviceConnection, deviceName: String) {
        this.camera = camera
        this.connection = connection
        this.deviceName = deviceName
    }

    val recording: Boolean get() = camera?.recording()?.active == true

    /** Stops streaming (flushing queued images), then releases the USB descriptor. */
    fun close() {
        camera?.let {
            it.stop()
            it.close()
        }
        camera = null
        connection?.close()  // only after the native side released the descriptor
        connection = null
        deviceName = null
    }
}
