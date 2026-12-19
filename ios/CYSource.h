#import <Foundation/Foundation.h>

// Frame callback is serial. Bytes are borrowed only for the duration of the call.
// Start once per instance. Stop is asynchronous, completion runs on the main queue.
@interface CYSource : NSObject
@property(nonatomic,copy) void (^frame)(const uint8_t *, size_t, int, int, size_t, BOOL);
@property(nonatomic,copy) void (^finished)(NSString *);
- (void)startUSB;
- (void)stop;
@end
