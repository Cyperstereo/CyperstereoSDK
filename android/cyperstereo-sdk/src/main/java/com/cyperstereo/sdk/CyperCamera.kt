package com.cyperstereo.sdk

import android.hardware.usb.UsbDeviceConnection
import android.view.Surface
import java.io.IOException

/**
 * One Cyperstereo camera opened through [UsbDeviceConnection].
 *
 * The connection (and its file descriptor) stays owned by the caller: call
 * [close] first, then `connection.close()`. Methods are thread-safe; preview
 * frames are rendered by a native thread into the surface set with [setSurface].
 */
class CyperCamera private constructor(private var handle: Long) : AutoCloseable {

    data class Info(
        val serial: String,
        val profile: String,
        val name: String,
        val frameWidth: Int,
        val frameHeight: Int,
        val fps: Int,
        val camWidth: Int,
        /** Planes shown by the preview and saved by snapshots; final after the first frame. */
        val images: Int,
    )

    data class Status(
        val frames: Long,
        val hostFps: Double,
        /** Rate stamped in the metadata row, 0 when the bitstream does not report it. */
        val cameraFps: Int,
        val imuRateHz: Int,
        val imageDrops: Int,
        val imuDrops: Int,
        val metaBad: Long,
        val imageTimestamp: Double,
        val hardwareVersion: Long,
        val softwareVersion: Long,
        val exposureS: DoubleArray,
        val gain: DoubleArray,
        val temperatureC: DoubleArray,
    )

    data class ImuSample(
        val t: Double,
        val ax: Double, val ay: Double, val az: Double,
        val gx: Double, val gy: Double, val gz: Double,
        val temperature: Double,
    )

    data class Gnss(
        val timestamp: Double,
        val utc: String,
        val latitude: Double,
        val longitude: Double,
        val altitude: Double,
        val velocity: Double,
        val heading: Double,
        val hdop: Double,
        val fixType: Int,
        val satellites: Int,
    )

    sealed class SnapshotResult {
        /** Queued as `<dir>/camN/<stamp>.<format>`, stamp = image timestamp * 10000. */
        data class Saved(val stamp: String) : SnapshotResult()
        data class Failed(val error: String) : SnapshotResult()
    }

    data class Recording(
        val active: Boolean,
        val dir: String,
        /** Why the last recording stopped on its own; empty otherwise. */
        val error: String,
        /** Frame sets queued for writing. */
        val sets: Long,
        val written: Long,
        /** ISP busy or write queue full (storage too slow). */
        val dropped: Long,
        val failed: Long,
        val pending: Long,
        val imuRows: Long,
    )

    private fun h(): Long {
        check(handle != 0L) { "camera closed" }
        return handle
    }

    val info: Info
        get() {
            val s = nativeInfoStrings(h())
            val i = nativeInfoInts(h())
            return Info(s[0], s[1], s[2], i[0], i[1], i[2], i[3], i[4])
        }

    /** Error that stopped streaming (disconnect, ISP failure), or null. */
    val error: String? get() = nativeError(h())

    @Throws(IOException::class)
    fun start() = nativeStart(h())

    fun stop() = nativeStop(h())

    fun setSurface(surface: Surface?) = nativeSetSurface(h(), surface)

    /** ISP runs only for preview frames: [fps] per second, grid scaled to [maxWidth]. */
    fun setPreview(fps: Double, maxWidth: Int) = nativeSetPreview(h(), fps, maxWidth)

    /** -1 = grid of all planes, 0 until images - 1 = a single plane. */
    fun setZoom(slot: Int) = nativeSetZoom(h(), slot)

    fun drainImu(): List<ImuSample> {
        val v = nativeDrainImu(h())
        return List(v.size / 8) { i ->
            val o = i * 8
            ImuSample(v[o], v[o + 1], v[o + 2], v[o + 3], v[o + 4], v[o + 5], v[o + 6], v[o + 7])
        }
    }

    fun status(): Status {
        val v = nativeStatus(h())
        return Status(
            frames = v[0].toLong(), hostFps = v[1], cameraFps = v[2].toInt(),
            imuRateHz = v[3].toInt(), imageDrops = v[4].toInt(), imuDrops = v[5].toInt(),
            metaBad = v[6].toLong(), imageTimestamp = v[7],
            hardwareVersion = v[8].toLong(), softwareVersion = v[9].toLong(),
            exposureS = v.copyOfRange(10, 14), gain = v.copyOfRange(14, 18),
            temperatureC = v.copyOfRange(18, 22),
        )
    }

    fun gnss(): Gnss? {
        val v = nativeGnss(h()) ?: return null
        return Gnss(v[0], nativeGnssUtc(h()) ?: "", v[1], v[2], v[3], v[4], v[5], v[6],
            v[7].toInt(), v[8].toInt())
    }

    /** Saves the ISP output of the next frame under [dir]; poll [snapshotResult]. */
    fun snapshot(dir: String, format: String = "png") = nativeSnapshot(h(), dir, format)

    fun snapshotResult(): SnapshotResult? {
        val r = nativeSnapshotResult(h()) ?: return null
        return if (r.startsWith("1")) SnapshotResult.Saved(r.substring(1))
        else SnapshotResult.Failed(r.substring(1))
    }

    /**
     * Records into [dir] with the desktop cyper_stream layout: `camN/<stamp>.<format>`,
     * `imu/imu.csv` (t,gx,gy,gz,ax,ay,az) and `gnss/gnss.csv`.
     * [rateHz] 0 keeps the SDK choice (every 2nd frame on SmartSens-family boards,
     * every 3rd otherwise); > 0 saves one frame set per 1/rateHz seconds.
     */
    @Throws(IOException::class)
    fun startRecording(dir: String, rateHz: Double = 0.0, format: String = "jpg") =
        nativeStartRecording(h(), dir, rateHz, format)

    /** Queued images keep being written; [recording] shows `pending`. */
    fun stopRecording() = nativeStopRecording(h())

    fun recording(): Recording {
        val c = nativeRecordingCounts(h())
        val s = nativeRecordingStrings(h())
        return Recording(c[0] != 0L, s[0], s[1], c[1], c[2], c[3], c[4], c[5], c[6])
    }

    override fun close() {
        if (handle != 0L) {
            nativeClose(handle)
            handle = 0L
        }
    }

    companion object {
        /** Vendor / product IDs of the FX3 camera (also in res/xml/device_filter.xml). */
        const val VENDOR_ID = 0x04B4
        val PRODUCT_IDS = setOf(0x00F8, 0x00F9)

        init {
            System.loadLibrary("cyperstereo")
        }

        @Throws(IOException::class)
        fun open(connection: UsbDeviceConnection): CyperCamera =
            CyperCamera(nativeOpen(connection.fileDescriptor))

        @JvmStatic private external fun nativeOpen(fd: Int): Long
        @JvmStatic private external fun nativeClose(handle: Long)
        @JvmStatic private external fun nativeInfoStrings(handle: Long): Array<String>
        @JvmStatic private external fun nativeInfoInts(handle: Long): IntArray
        @JvmStatic private external fun nativeStart(handle: Long)
        @JvmStatic private external fun nativeStop(handle: Long)
        @JvmStatic private external fun nativeError(handle: Long): String?
        @JvmStatic private external fun nativeSetSurface(handle: Long, surface: Surface?)
        @JvmStatic private external fun nativeSetPreview(handle: Long, fps: Double, maxWidth: Int)
        @JvmStatic private external fun nativeSetZoom(handle: Long, slot: Int)
        @JvmStatic private external fun nativeDrainImu(handle: Long): DoubleArray
        @JvmStatic private external fun nativeStatus(handle: Long): DoubleArray
        @JvmStatic private external fun nativeGnss(handle: Long): DoubleArray?
        @JvmStatic private external fun nativeGnssUtc(handle: Long): String?
        @JvmStatic private external fun nativeSnapshot(handle: Long, dir: String, format: String)
        @JvmStatic private external fun nativeSnapshotResult(handle: Long): String?
        @JvmStatic private external fun nativeStartRecording(handle: Long, dir: String, rateHz: Double, format: String)
        @JvmStatic private external fun nativeStopRecording(handle: Long)
        @JvmStatic private external fun nativeRecordingCounts(handle: Long): LongArray
        @JvmStatic private external fun nativeRecordingStrings(handle: Long): Array<String>
    }
}
