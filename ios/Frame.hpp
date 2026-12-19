#pragma once
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <sstream>
#include <iomanip>
#include <locale>
#include "../src/usb/uvc/macos/frame_integrity.h"
#include "../src/usb/uvc/bayer_format.h"
#include "../src/usb/uvc/pps_sensor_time.h"

namespace cyperstereo { namespace mobile {
// The width passed by CoreVideo counts two-byte transport pixels.
inline int lanes(int w, int h) {
    int plane = h == 1024 ? 1280 : h == 1080 ? 1920 : h == 1200 ? 1600 : 0;
    return !plane ? 0 : w == plane ? 2 : w == plane * 2 ? 4 : 0;
}
struct Motion {
    PpsSample time;
    double gyro[3], acc[3], temperature;
};

struct Frame {
    int width, height, count, physicalLanes, hw, sw;
    bool oriented;
    PpsSample time;
    std::vector<Motion> imu;
    std::vector<uint8_t> raw; // original YUYV, including telemetry

    // 2x2 Bayer cells rendered as RGB. Only the first two lanes contain metadata.
    std::vector<uint8_t> rgb(int channel) const {
        if (channel < 0 || channel >= count) return {};
        const bool flip = channel < 2 && IsAr0234FamilyHardware(hw) && !oriented;
        const bool redFirst = SelectBayerConversion(hw,sw,channel) ==
                              BayerConversion::kColorBayerBg2Bgr;
        int size = width*height/4;
        std::vector<uint8_t> result(size*3);
        for (int y=0; y<height; y+=2) {
            const auto *row = raw.data()+y*width*physicalLanes+channel;
            const auto *next = row + width*physicalLanes;
            if (y==height-2 && channel<2) next = row-width*physicalLanes;
            for (int x=0; x<width; x+=2) {
                int index = (y/2)*(width/2)+x/2;
                auto *pixel = result.data()+3*(flip ? size-1-index : index);
                int i=x*physicalLanes;
                pixel[redFirst ? 0 : 2]=row[i];
                pixel[1]=(int(row[i+physicalLanes])+next[i]+1)/2;
                pixel[redFirst ? 2 : 0]=next[i+physicalLanes];
            }
        }
        return result;
    }
};
class Decoder {
    uvc::macos::FrameIntegrityGuard guard;
    int width=0,height=0,confirmed=0;
    uint32_t lastSec=0;
    bool haveSec=false;
    double lastImu=-1;
public:
    // Returns a diagnostic, or nullptr on success. No CVPixelBuffer escapes.
    const char *read(const uint8_t *src, size_t bytes, int w,int h,size_t stride,
                     bool uyvy, Frame &f) {
        int n=lanes(w,h);
        if (!n) return "Unsupported transport size";
        const size_t row=w*2;
        if (!src || stride<row || bytes<row || stride>(bytes-row)/(h-1))
            return "Truncated frame";
        if (w!=width || h!=height) {
            *this=Decoder{};
            width=w; height=h; guard.Configure(w,h);
        }
        f.raw.resize(row*h);
        for (int y=0;y<h;++y) {
            auto *dst=f.raw.data()+row*y;
            const auto *p=src+stride*y;
            if (!uyvy) std::memcpy(dst,p,row);
            else for (size_t i=0;i<row;i+=2) {dst[i]=p[i+1];dst[i+1]=p[i];}
        }
        auto check=guard.Check(f.raw.data(),f.raw.size());
        if (!check.ok) {confirmed=0; haveSec=false; return check.reason;}
        f.width=w*2/n; f.height=h; f.count=n; f.physicalLanes=n; f.imu.clear();
        auto word=[&](int i)->uint16_t {
            auto p=f.raw.data()+row*(h-1)+i*n;
            return p[0]+256*p[1];
        };
        f.hw=word(0); f.sw=word(1);
        f.oriented=word(125)==0xf11f;
        const auto layout=GetSmartSensMetadataLayout(f.hw,f.sw);
        int slots=layout.imu_samples_per_frame;
        if (HasFrameRateMarkerLayout(f.hw,f.sw) && FrameRateFromMarker(word(kFrameRateMarkerCol)))
            slots+=ImuExtSlotsFromInfo(word(kImuExtInfoCol));
        uint16_t cols[8];
        for(int i=0;i<8;++i) cols[i]=word(kPpsImageCol+i);
        PpsMetaBlock p{};
        bool valid=DecodePpsMetaBlock(cols,word(kPpsImuHeaderCol),&p) && p.imu_entries<=slots;
        confirmed=valid ? (std::min)(confirmed+1,kPpsConfirmFrames) : 0;
        if (confirmed<kPpsConfirmFrames) {p={};haveSec=false;}
        if (p.has_image_time) {lastSec=p.sec;haveSec=true;}
        f.time={check.timestamp_seconds,PpsTimeNs(p.sec,p.sub),p.status,p.has_image_time,
                bool(p.status&kPpsStatusSynced),bool(p.status&kPpsStatusLocked)};
        for (int i=0;i<slots;++i) {
            int b=ImuSlotBaseCol(i,layout.imu_samples_per_frame);
            int any=0;
            for(int j=0;j<kImuWordsPerSample;++j) any|=word(b+j);
            if (!any || word(b)>=10000 || word(b+1)>=43200) break;
            double t=word(2)*43200.0+word(b+1)+word(b)/10000.0;
            t+=43200*std::round((f.time.device_ts-t)/43200);
            if(std::abs(t-f.time.device_ts)>0.5) break;
            if(t<=lastImu) continue;
            if(!f.imu.empty() && t-lastImu>0.050001) break;
            Motion m{};
            int temp=int16_t(word(b+8));
            m.temperature=(temp>1023 ? temp-2048 : temp)*0.125+23;
            if(m.temperature < -45 || m.temperature>130 ||
               (!f.imu.empty() && std::abs(m.temperature-f.imu.back().temperature)>8)) break;
            m.time=f.time; m.time.device_ts=t; m.time.ns=0;
            if(haveSec && i<p.imu_entries) {
                int c=kPpsImuHeaderCol+1+2*i;
                uint32_t sub=((word(c)&255u)<<16)|word(c+1);
                if(sub<kPpsTicksPerSec)
                    m.time.ns=PpsTimeNs(PpsSecondsNear(lastSec,word(c)>>8),sub);
            }
            m.time.valid=m.time.ns!=0;
            for(int j=0;j<3;++j) {
                m.acc[j]=int16_t(word(b+2+j))*0.00018310546875*9.7887;
                m.gyro[j]=int16_t(word(b+5+j))*0.0010652644178602;
            }
            f.imu.push_back(m);lastImu=t;
        }
        return nullptr;
    }
};
}}
