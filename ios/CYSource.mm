#import "CYSource.h"
#import <AVFoundation/AVFoundation.h>
#include "Frame.hpp"
#include <atomic>
using cyperstereo::mobile::lanes;
static NSString *PixelCode(OSType value) {
    char code[5]={};
    for(int i=0;i<4;i++) {
        unsigned c=(value >> (24-8*i))&255;
        code[i]=(c>=32 && c<=126) ? char(c) : '?';
    }
    return [NSString stringWithUTF8String:code];
}
@interface CYSource () <AVCaptureVideoDataOutputSampleBufferDelegate>
@end

@implementation CYSource {
    dispatch_queue_t _queue;
    AVCaptureSession *_session;
    AVCaptureVideoDataOutput *_output;
    std::atomic_bool _cancel;
    bool _ended;
    double _last;
}
- (instancetype)init {
    if ((self=[super init])) {
        _queue=dispatch_queue_create("com.cyperstereo.capture",DISPATCH_QUEUE_SERIAL);
        _cancel=false;
    }
    return self;
}
- (void)finish:(NSString *)reason {
    if (_ended) return;
    _ended=true;
    _cancel=true;
    [_output setSampleBufferDelegate:nil queue:NULL];
    [_session stopRunning];
    _session=nil;
    _output=nil;
    dispatch_async(dispatch_get_main_queue(),^{ self.finished(reason); });
}
- (void)stop {
    _cancel=true;
    dispatch_async(_queue,^{ [self finish:@"已停止"]; });
}
- (void)startUSB {
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL granted){
        dispatch_async(self->_queue,^{
            if (self->_cancel) return;
            if (!granted) { [self finish:@"请在设置中允许相机访问"]; return; }
            [self configure];
        });
    }];
}
- (void)watchUSB {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW,NSEC_PER_SEC),_queue,^{
        if (self->_cancel) return;
        if (NSProcessInfo.processInfo.systemUptime-self->_last>5)
            [self finish:@"USB 5 秒未收到帧，请检查连接、供电和从机触发"];
        else [self watchUSB];
    });
}
- (void)configure {
    AVCaptureDeviceDiscoverySession *devices=[AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:@[AVCaptureDeviceTypeExternal]
        mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionUnspecified];
    NSMutableOrderedSet<NSString *> *seen=[NSMutableOrderedSet orderedSet];
    AVCaptureDevice *camera=nil;
    AVCaptureDeviceFormat *format=nil;
    for (AVCaptureDevice *d in devices.devices) {
        for (AVCaptureDeviceFormat *f in d.formats) {
            auto desc=f.formatDescription;
            auto sz=CMVideoFormatDescriptionGetDimensions(desc);
            auto type=CMFormatDescriptionGetMediaSubType(desc);
            [seen addObject:[NSString stringWithFormat:@"%@ %d×%d %@",d.localizedName,
                sz.width,sz.height,PixelCode(type)]];
            if (!lanes(sz.width,sz.height) || (type!=kCVPixelFormatType_422YpCbCr8_yuvs &&
                                              type!=kCVPixelFormatType_422YpCbCr8)) continue;
            if (camera && camera!=d) {
                [self finish:@"检测到多台相机，请只连接一台"];return;
            }
            camera=d;
            if (!format || type==kCVPixelFormatType_422YpCbCr8_yuvs) format=f;
        }
    }
    if (!camera) {
        [self finish:devices.devices.count ? [NSString stringWithFormat:@"无匹配的 yuvs / 2vuy。检测到 %@",[seen.array componentsJoinedByString:@"，"]] :
                                             @"未发现 USB 相机，请检查线缆和供电"];
        return;
    }
    NSError *err=nil;
    AVCaptureDeviceInput *input=[AVCaptureDeviceInput deviceInputWithDevice:camera error:&err];
    _session=[AVCaptureSession new];
    _output=[AVCaptureVideoDataOutput new];
    _output.alwaysDiscardsLateVideoFrames=YES;
    if (!input || ![_session canAddInput:input]) {
        [self finish:err.localizedDescription ?: @"无法打开外接相机"];return;
    }
    [_session addInput:input];
    if (![_session canAddOutput:_output]) { [self finish:@"无法配置 USB 输出"];return; }
    [_session addOutput:_output];
    if (![_session canSetSessionPreset:AVCaptureSessionPresetInputPriority]) {
        [self finish:@"系统不支持原始输入优先模式"];return;
    }
    _session.sessionPreset=AVCaptureSessionPresetInputPriority;
    if (![camera lockForConfiguration:&err]) { [self finish:err.localizedDescription];return; }
    @try {
        camera.activeFormat=format;
    } @finally {
        [camera unlockForConfiguration];
    }
    NSNumber *type=@(CMFormatDescriptionGetMediaSubType(format.formatDescription));
    if (![_output.availableVideoPixelFormatTypes containsObject:type]) {
        NSMutableArray *names=[NSMutableArray array];
        for (NSNumber *fmt in _output.availableVideoPixelFormatTypes)
            [names addObject:PixelCode(fmt.unsignedIntValue)];
        [self finish:[NSString stringWithFormat:@"%@ 需要 %@，系统仅提供 %@",camera.localizedName,
                     PixelCode(type.unsignedIntValue),[names componentsJoinedByString:@", "]]];return;
    }
    _output.videoSettings=@{(__bridge id)kCVPixelBufferPixelFormatTypeKey:type};
    AVCaptureConnection *conn=[_output connectionWithMediaType:AVMediaTypeVideo];
    if (conn.isVideoMirroringSupported) {
        conn.automaticallyAdjustsVideoMirroring=NO;
        conn.videoMirrored=NO;
    }
    if ([conn isVideoRotationAngleSupported:0]) conn.videoRotationAngle=0;
    [_output setSampleBufferDelegate:self queue:_queue];
    [_session startRunning];
    if (!_session.isRunning) {
        [self finish:@"相机采集会话启动失败，请重新连接 USB 相机"];return;
    }
    _last=NSProcessInfo.processInfo.systemUptime;
    [self watchUSB];
}
- (void)captureOutput:(AVCaptureOutput *)output didOutputSampleBuffer:(CMSampleBufferRef)sample
       fromConnection:(AVCaptureConnection *)connection {
    if (_cancel) return;
    CVPixelBufferRef b=CMSampleBufferGetImageBuffer(sample);
    if (!b) return;
    OSType fmt=CVPixelBufferGetPixelFormatType(b);
    if (CVPixelBufferIsPlanar(b) || (fmt!=kCVPixelFormatType_422YpCbCr8_yuvs &&
                                     fmt!=kCVPixelFormatType_422YpCbCr8)) {
        [self finish:@"USB 字节格式已改变，停止采集"];return;
    }
    if (CVPixelBufferLockBaseAddress(b,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess) return;
    _last=NSProcessInfo.processInfo.systemUptime;
    self.frame((const uint8_t *)CVPixelBufferGetBaseAddress(b),CVPixelBufferGetDataSize(b),
               (int)CVPixelBufferGetWidth(b),(int)CVPixelBufferGetHeight(b),
               CVPixelBufferGetBytesPerRow(b),fmt==kCVPixelFormatType_422YpCbCr8);
    CVPixelBufferUnlockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
}

@end
