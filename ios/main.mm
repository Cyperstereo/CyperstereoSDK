#import <UIKit/UIKit.h>
#import "CYSource.h"
#include "Recorder.hpp"
#include <atomic>

using namespace cyperstereo::mobile;

static UIImage *preview(const Frame &f,int i) {
    auto rgb=f.rgb(i);
    NSData *bytes=[NSData dataWithBytes:rgb.data() length:rgb.size()];
    CGDataProviderRef provider=CGDataProviderCreateWithCFData((__bridge CFDataRef)bytes);
    CGColorSpaceRef space=CGColorSpaceCreateDeviceRGB();
    CGImageRef image=CGImageCreate(f.width/2,f.height/2,8,24,f.width/2*3,
        space,kCGImageAlphaNone,provider,nullptr,false,kCGRenderingIntentDefault);
    UIImage *result=image ? [UIImage imageWithCGImage:image] : nil;
    if(image) CGImageRelease(image);
    CGColorSpaceRelease(space);
    CGDataProviderRelease(provider);
    return result;
}

@interface CameraView : UIViewController
@end

@implementation CameraView {
    UIButton *_capture,*_save;
    UILabel *_status,*_files;
    UISegmentedControl *_planes;
    UIImageView *_views[4];
    CYSource *_source;
    std::atomic_bool _recording,_pending;
    std::atomic_uint _take;
    unsigned _current;
    Decoder _decoder;
    Frame _frame;
    std::unique_ptr<Recorder> _writer;
    NSUInteger _accepted,_rejected,_saved;
    double _lastUI,_begin;
}
- (void)viewDidLoad {
    [super viewDidLoad];
    _recording=false; _pending=false; _take=0;
    self.view.backgroundColor=UIColor.systemBackgroundColor;
    UIStackView *stack=[UIStackView new];
    stack.axis=UILayoutConstraintAxisVertical;
    stack.spacing=10; stack.translatesAutoresizingMaskIntoConstraints=NO;
    [self.view addSubview:stack];
    UILayoutGuide *area=self.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [stack.leadingAnchor constraintEqualToAnchor:area.leadingAnchor constant:14],
        [stack.trailingAnchor constraintEqualToAnchor:area.trailingAnchor constant:-14],
        [stack.topAnchor constraintEqualToAnchor:area.topAnchor constant:10],
        [stack.bottomAnchor constraintEqualToAnchor:area.bottomAnchor constant:-10]]];
    UILabel *title=[UILabel new]; title.text=@"Cyperstereo · iPad USB";
    title.font=[UIFont boldSystemFontOfSize:25];[stack addArrangedSubview:title];
    _planes=[[UISegmentedControl alloc] initWithItems:@[@"自动",@"单目",@"三目",@"四目"]];
    _planes.selectedSegmentIndex=0;
    [stack addArrangedSubview:_planes];
    UIStackView *grid=[UIStackView new];
    grid.axis=UILayoutConstraintAxisVertical;grid.spacing=4;
    grid.distribution=UIStackViewDistributionFillEqually;
    for(int i=0;i<4;i+=2){
        UIStackView *row=[UIStackView new];row.spacing=4;
        row.distribution=UIStackViewDistributionFillEqually;
        for(int j=i;j<i+2;++j){
            UIImageView *v=[UIImageView new];
            v.backgroundColor=UIColor.blackColor;
            v.contentMode=UIViewContentModeScaleAspectFit;
            [v setContentCompressionResistancePriority:1 forAxis:UILayoutConstraintAxisVertical];
            [v setContentCompressionResistancePriority:1 forAxis:UILayoutConstraintAxisHorizontal];
            [v setContentHuggingPriority:1 forAxis:UILayoutConstraintAxisVertical];
            _views[j]=v;[row addArrangedSubview:v];
        }
        [grid addArrangedSubview:row];
    }
    [stack addArrangedSubview:grid];
    _status=[UILabel new];_files=[UILabel new];
    for(UILabel *label in @[_status,_files]){
        label.numberOfLines=0;label.font=[UIFont monospacedSystemFontOfSize:13 weight:UIFontWeightRegular];
        [stack addArrangedSubview:label];
    }
    _status.text=@"请用 USB 连接一台相机，点击 Capture 开始采集";
    _files.text=@"保存至「文件」→ 我的设备 → Cyperstereo";
    _capture=[UIButton buttonWithConfiguration:UIButtonConfiguration.filledButtonConfiguration primaryAction:nil];
    _save=[UIButton buttonWithConfiguration:UIButtonConfiguration.tintedButtonConfiguration primaryAction:nil];
    [_capture setTitle:@"Capture · 开始" forState:UIControlStateNormal];
    [_save setTitle:@"Save · 保存" forState:UIControlStateNormal];_save.enabled=NO;
    [_capture addTarget:self action:@selector(toggleCapture) forControlEvents:UIControlEventTouchUpInside];
    [_save addTarget:self action:@selector(toggleSave) forControlEvents:UIControlEventTouchUpInside];
    UIStackView *buttons=[[UIStackView alloc] initWithArrangedSubviews:@[_capture,_save]];
    buttons.distribution=UIStackViewDistributionFillEqually; buttons.spacing=10;
    [stack addArrangedSubview:buttons];
    [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(background:)
        name:UIApplicationDidEnterBackgroundNotification object:nil];
}
- (void)background:(NSNotification *)note { [_source stop]; }
- (void)toggleSave {
    if(_recording) { _recording=false; }
    else { ++_take;_recording=true; }
    [_save setTitle:_recording ? @"停止保存" : @"Save · 保存" forState:UIControlStateNormal];
}
- (void)toggleCapture {
    if(_source){ _capture.enabled=NO; _save.enabled=NO; [_source stop];return; }
    _decoder=Decoder{};_lastUI=0;_begin=0;_accepted=_rejected=_saved=0;
    _planes.enabled=NO;
    for(int i=0;i<4;++i)_views[i].image=nil;
    _status.text=@"正在连接，等待有效原始帧…";
    [_capture setTitle:@"停止采集" forState:UIControlStateNormal];
    _source=[CYSource new];
    __weak CameraView *weakSelf=self;
    const int choices[]={0,1,3,4};
    int selected=choices[_planes.selectedSegmentIndex];
    _source.frame=^(const uint8_t *data,size_t bytes,int width,int height,size_t stride,BOOL swap){
        CameraView *owner=weakSelf;
        if(!owner)return;
        const char *issue=owner->_decoder.read(data,bytes,width,height,stride,swap,owner->_frame);
        int requested=selected;
        if(!issue && requested) {
            if(requested>owner->_frame.physicalLanes) issue="camera count";
            else owner->_frame.count=requested;
        }
        [owner received:issue];
    };
    _source.finished=^(NSString *reason){
        CameraView *owner=weakSelf;
        if(!owner)return;
        owner->_writer.reset(); owner->_source=nil;
        owner->_recording=false;
        owner->_status.text=reason;
        owner->_capture.enabled=owner->_planes.enabled=YES;
        owner->_save.enabled=NO;
        [owner->_capture setTitle:@"Capture · 开始" forState:UIControlStateNormal];
        [owner->_save setTitle:@"Save · 保存" forState:UIControlStateNormal];
    };
    [_source startUSB];
}
- (void)received:(const char *)issue {
    double now=NSProcessInfo.processInfo.systemUptime;
    if(issue) ++_rejected;
    else {
        if(!_accepted) _begin=now;
        ++_accepted;
        if(!_recording) _writer.reset();
        else try {
            unsigned take=_take.load();
            if(!_writer || take!=_current){
                _current=take;
                NSString *folder=[@"capture-" stringByAppendingString:NSUUID.UUID.UUIDString];
                NSURL *url=[NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory
                    inDomains:NSUserDomainMask].firstObject;
                if(!url)throw std::runtime_error("Documents unavailable");
                _writer=std::make_unique<Recorder>([url URLByAppendingPathComponent:folder].fileSystemRepresentation,_frame);
                _saved=0;
                dispatch_async(dispatch_get_main_queue(),^{ self->_files.text=folder; });
            }
            _writer->write(_frame); ++_saved;
        } catch(const std::exception &e) {
            _writer.reset();_recording=false;
            NSString *message=[NSString stringWithFormat:@"保存停止，请检查存储空间。%s",e.what()];
            dispatch_async(dispatch_get_main_queue(),^{
                self->_files.text=message;
                [self->_save setTitle:@"Save · 保存" forState:UIControlStateNormal];
            });
        }
    }
    if(now-_lastUI<0.125 || _pending.exchange(true)) return;
    _lastUI=now;
    NSMutableArray<UIImage *> *images=[NSMutableArray array];
    NSString *label;
    if(issue) label=[NSString stringWithFormat:@"USB 无效帧 %s · 累计拒收 %lu，请检查原始格式",issue,(unsigned long)_rejected];
    else {
        for(int i=0;i<_frame.count;++i) [images addObject:preview(_frame,i) ?: [UIImage new]];
        double fps=_accepted>1 ? (_accepted-1)/(now-_begin) : 0;
        label=[NSString stringWithFormat:@"%d × %d · %d 目 · %.1f fps · IMU %lu\n设备 %.4f s · PPS %@ · 保存 %lu · 拒收 %lu",
            _frame.width,_frame.height,_frame.count,fps,(unsigned long)_frame.imu.size(),_frame.time.device_ts,
            !_frame.time.valid?@"无":_frame.time.locked?@"锁定":_frame.time.synced?@"同步":@"未同步",
            (unsigned long)_saved,(unsigned long)_rejected];
    }
    dispatch_async(dispatch_get_main_queue(),^{
        self->_status.text=label;
        if(images.count) self->_save.enabled=YES;
        for(NSUInteger i=0;i<images.count;++i) self->_views[i].image=images[i];
        self->_pending=false;
    });
}
@end

@interface App : UIResponder<UIApplicationDelegate>
@property(nonatomic,strong) UIWindow *window;
@end
@implementation App
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)options {
    self.window=[[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];
    self.window.rootViewController=[CameraView new];
    [self.window makeKeyAndVisible];
    return YES;
}
@end
int main(int argc,char **argv){
    @autoreleasepool {return UIApplicationMain(argc,argv,nil,NSStringFromClass(App.class));}
}
