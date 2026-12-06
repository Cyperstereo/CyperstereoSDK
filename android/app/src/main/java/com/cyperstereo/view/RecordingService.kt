package com.cyperstereo.view

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper

/**
 * Keeps the process in the foreground while CameraHolder.camera records, so
 * recording continues with the screen off or the app in the background.
 */
class RecordingService : Service() {

    private val main = Handler(Looper.getMainLooper())
    private val ticker = object : Runnable {
        override fun run() {
            if (!update()) return
            main.postDelayed(this, 1000)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            CameraHolder.camera?.stopRecording()
            finish()
            return START_NOT_STICKY
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "录制", NotificationManager.IMPORTANCE_LOW))
        val notification = notification("正在录制")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        else
            startForeground(NOTIFICATION_ID, notification)
        main.removeCallbacks(ticker)
        main.post(ticker)
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        main.removeCallbacks(ticker)
        super.onDestroy()
    }

    /** False once the recording ended; then the service stops itself. */
    private fun update(): Boolean {
        val camera = CameraHolder.camera ?: return finish()
        camera.error?.let {
            // Unplugged or failed while the activity may be gone: release the camera here.
            CameraHolder.close()
            return finish()
        }
        val r = camera.recording()
        if (!r.active) return finish()
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID,
            notification("已存 ${r.written} 组，丢弃 ${r.dropped}，IMU ${r.imuRows} 行"))
        return true
    }

    private fun finish(): Boolean {
        main.removeCallbacks(ticker)
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
        return false
    }

    private fun notification(text: String): Notification {
        val open = PendingIntent.getActivity(this, 0,
            Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.presence_video_online)
            .setContentTitle("Cyperstereo 录制中")
            .setContentText(text)
            .setContentIntent(open)
            .setOngoing(true)
            .build()
    }

    companion object {
        private const val CHANNEL = "recording"
        private const val NOTIFICATION_ID = 1
        private const val ACTION_STOP = "com.cyperstereo.view.STOP_RECORDING"

        fun start(context: Context) =
            context.startForegroundService(Intent(context, RecordingService::class.java))

        fun stop(context: Context) =
            context.startService(Intent(context, RecordingService::class.java).setAction(ACTION_STOP))
    }
}
