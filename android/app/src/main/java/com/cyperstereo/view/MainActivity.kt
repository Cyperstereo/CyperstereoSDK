package com.cyperstereo.view

import android.Manifest
import android.app.Activity
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.ContextCompat
import com.cyperstereo.sdk.CyperCamera
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : Activity(), SurfaceHolder.Callback {

    private lateinit var usb: UsbManager
    private lateinit var preview: SurfaceView
    private lateinit var statusText: TextView
    private lateinit var connectButton: Button
    private lateinit var snapshotButton: Button
    private lateinit var recordButton: Button
    private lateinit var zoomButton: Button

    private var surfaceReady = false
    private var zoom = -1
    private var imuTotal = 0L
    private var lastImu: CyperCamera.ImuSample? = null
    private val main = Handler(Looper.getMainLooper())

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val dev = intent.usbDevice() ?: return
            when (intent.action) {
                ACTION_USB_PERMISSION ->
                    if (intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)) open(dev)
                    else toast(getString(R.string.usb_denied))
                UsbManager.ACTION_USB_DEVICE_DETACHED ->
                    if (dev.deviceName == CameraHolder.deviceName) disconnect("相机已断开")
            }
        }
    }

    private val ticker = object : Runnable {
        override fun run() {
            refreshStatus()
            main.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        usb = getSystemService(UsbManager::class.java)
        preview = findViewById(R.id.preview)
        statusText = findViewById(R.id.status)
        connectButton = findViewById(R.id.connect)
        snapshotButton = findViewById(R.id.snapshot)
        recordButton = findViewById(R.id.record)
        zoomButton = findViewById(R.id.zoom)
        preview.holder.addCallback(this)

        connectButton.setOnClickListener { if (CameraHolder.camera == null) connect() else disconnect(null) }
        snapshotButton.setOnClickListener { snapshot() }
        recordButton.setOnClickListener { toggleRecording() }
        zoomButton.setOnClickListener { cycleZoom() }

        val filter = IntentFilter(ACTION_USB_PERMISSION).apply {
            addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        // Our own PendingIntent and protected system broadcasts still arrive.
        ContextCompat.registerReceiver(this, usbReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)

        if (CameraHolder.camera != null) attached()  // still recording from before
        else if (intent?.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) connect()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (intent.action == UsbManager.ACTION_USB_DEVICE_ATTACHED && CameraHolder.camera == null) connect()
    }

    override fun onDestroy() {
        main.removeCallbacks(ticker)
        unregisterReceiver(usbReceiver)
        // A running recording keeps the camera; RecordingService watches it.
        if (CameraHolder.recording) CameraHolder.camera?.setSurface(null)
        else CameraHolder.close()
        super.onDestroy()
    }

    private fun connect() {
        val wanted = mutableListOf(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU)
            wanted += Manifest.permission.POST_NOTIFICATIONS  // recording notification; optional
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(wanted.toTypedArray(), REQUEST_PERMISSIONS)
            return
        }
        val dev = usb.deviceList.values.firstOrNull {
            it.vendorId == CyperCamera.VENDOR_ID && it.productId in CyperCamera.PRODUCT_IDS
        } ?: return toast(getString(R.string.no_camera))
        if (usb.hasPermission(dev)) {
            open(dev)
        } else {
            val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) PendingIntent.FLAG_MUTABLE else 0
            val request = Intent(ACTION_USB_PERMISSION).setPackage(packageName)
            usb.requestPermission(dev, PendingIntent.getBroadcast(this, 0, request, flags))
        }
    }

    override fun onRequestPermissionsResult(code: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(code, permissions, results)
        if (code != REQUEST_PERMISSIONS) return
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) connect()
        else toast(getString(R.string.need_camera_permission))
    }

    private fun open(dev: UsbDevice) {
        if (CameraHolder.camera != null) return
        val conn = usb.openDevice(dev) ?: return toast(getString(R.string.usb_denied))
        try {
            val cam = CyperCamera.open(conn)
            cam.setPreview(15.0, 1280)
            cam.setZoom(-1)
            cam.start()
            CameraHolder.set(cam, conn, dev.deviceName)
        } catch (e: Exception) {
            conn.close()
            return toast("打开相机失败：${e.message}")
        }
        zoom = -1
        imuTotal = 0
        attached()
    }

    /** UI state for the camera in CameraHolder (newly opened or kept across recreation). */
    private fun attached() {
        val cam = CameraHolder.camera ?: return
        if (surfaceReady) cam.setSurface(preview.holder.surface)
        connectButton.setText(R.string.disconnect)
        listOf(snapshotButton, recordButton, zoomButton).forEach { it.isEnabled = true }
        updateRecordButton()
        updateAspect()
        main.removeCallbacks(ticker)
        main.post(ticker)
    }

    private fun disconnect(reason: String?) {
        main.removeCallbacks(ticker)
        if (CameraHolder.recording) RecordingService.stop(this)
        CameraHolder.close()
        connectButton.setText(R.string.connect)
        listOf(snapshotButton, recordButton, zoomButton).forEach { it.isEnabled = false }
        updateRecordButton()
        if (reason != null) toast(reason)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceReady = true
        CameraHolder.camera?.setSurface(holder.surface)
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        CameraHolder.camera?.setSurface(null)
    }

    private fun cycleZoom() {
        val cam = CameraHolder.camera ?: return
        val images = cam.info.images
        zoom = if (zoom + 1 >= images) -1 else zoom + 1
        cam.setZoom(zoom)
        updateAspect()
    }

    /** Keeps the SurfaceView at the aspect of the native preview grid (see cyper_session.cc). */
    private fun updateAspect() {
        val info = CameraHolder.camera?.info ?: return
        val tiles = if (zoom >= 0) 1 else info.images
        val cols = if (tiles == 1) 1 else 2
        val rows = (tiles + cols - 1) / cols
        val aspect = (cols * info.camWidth).toFloat() / (rows * info.frameHeight)
        val frame = findViewById<View>(R.id.preview_frame)
        frame.post {
            val w = frame.width
            val h = frame.height
            if (w == 0 || h == 0) return@post
            val lp = preview.layoutParams
            if (w / h.toFloat() > aspect) {
                lp.height = h; lp.width = (h * aspect).toInt()
            } else {
                lp.width = w; lp.height = (w / aspect).toInt()
            }
            preview.layoutParams = lp
        }
    }

    private fun stampedDir(kind: String): File {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        return File(getExternalFilesDir(kind), stamp)
    }

    private fun snapshot() {
        val cam = CameraHolder.camera ?: return
        cam.snapshot(File(getExternalFilesDir(null), "snapshots").absolutePath)
    }

    private fun toggleRecording() {
        val cam = CameraHolder.camera ?: return
        if (cam.recording().active) {
            cam.stopRecording()
            RecordingService.stop(this)
        } else {
            val dir = stampedDir("recordings")
            try {
                cam.startRecording(dir.absolutePath, 0.0, "jpg")
            } catch (e: Exception) {
                return toast("无法开始录制：${e.message}")
            }
            RecordingService.start(this)
            toast("录制到 ${dir.absolutePath}")
        }
        updateRecordButton()
    }

    private fun updateRecordButton() {
        recordButton.setText(if (CameraHolder.recording) R.string.stop_record else R.string.record)
    }

    private fun refreshStatus() {
        val cam = CameraHolder.camera ?: return disconnect(null)
        cam.error?.let { return disconnect("取流停止：$it") }
        val imu = cam.drainImu()
        imuTotal += imu.size
        if (imu.isNotEmpty()) lastImu = imu.last()
        when (val shot = cam.snapshotResult()) {
            is CyperCamera.SnapshotResult.Saved -> toast("已拍照 ${shot.stamp}")
            is CyperCamera.SnapshotResult.Failed -> toast("拍照失败：${shot.error}")
            null -> {}
        }
        updateRecordButton()
        val info = cam.info
        val s = cam.status()
        val r = cam.recording()
        val sb = StringBuilder()
        sb.appendLine("${info.serial}  ${info.profile}")
        sb.appendLine("${info.frameWidth}x${info.frameHeight}@${info.fps}  ${info.images} 路")
        sb.appendLine(String.format(Locale.US, "帧 %d  主机 %.1f fps  相机 %d fps", s.frames, s.hostFps, s.cameraFps))
        sb.appendLine("丢帧 ${s.imageDrops}  IMU 丢 ${s.imuDrops}  meta-bad ${s.metaBad}")
        if (r.active || r.written > 0) {
            sb.appendLine("录制${if (r.active) "中" else "已停"}：${r.sets} 组，已写 ${r.written}，" +
                "丢弃 ${r.dropped}，失败 ${r.failed}，排队 ${r.pending}，IMU ${r.imuRows} 行")
        }
        if (r.error.isNotEmpty()) sb.appendLine("录制停止：${r.error}")
        for (i in 0 until minOf(info.images, 4)) {
            sb.appendLine(String.format(Locale.US, "C%d 曝光 %.2f ms 增益 %.2f 温度 %.1f °C",
                i + 1, s.exposureS[i] * 1e3, s.gain[i], s.temperatureC[i]))
        }
        sb.appendLine("IMU ${s.imuRateHz} Hz  累计 $imuTotal")
        lastImu?.let {
            sb.appendLine(String.format(Locale.US, "acc %.2f %.2f %.2f", it.ax, it.ay, it.az))
            sb.appendLine(String.format(Locale.US, "gyr %.3f %.3f %.3f", it.gx, it.gy, it.gz))
        }
        val g = cam.gnss()
        sb.appendLine(if (g == null) "GNSS 无定位" else String.format(Locale.US,
            "GNSS %s fix %d sats %d\n%.7f, %.7f, %.1f m", g.utc, g.fixType, g.satellites,
            g.latitude, g.longitude, g.altitude))
        statusText.text = sb
    }

    private fun toast(text: String) = Toast.makeText(this, text, Toast.LENGTH_SHORT).show()

    private fun Intent.usbDevice(): UsbDevice? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU)
            getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        else @Suppress("DEPRECATION") getParcelableExtra(UsbManager.EXTRA_DEVICE)

    companion object {
        private const val ACTION_USB_PERMISSION = "com.cyperstereo.view.USB_PERMISSION"
        private const val REQUEST_PERMISSIONS = 1
    }
}
