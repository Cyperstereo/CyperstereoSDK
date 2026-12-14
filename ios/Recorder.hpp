#pragma once
#include "Frame.hpp"
#include <filesystem>
#include <memory>
#include <stdexcept>

namespace cyperstereo { namespace mobile {
namespace fs=std::filesystem;
// Single writer. frames.csv is the commit index; discard incomplete sets after an interruption.
class Recorder {
    fs::path dir;
    std::ofstream frames, imu;
    std::unique_ptr<PpsCsv> pps;
    int count, width, height, hw, sw;
    static void open(std::ofstream &s,const fs::path &p) {

        s.imbue(std::locale::classic());
        s.open(p,std::ios::binary);
        if(!s) throw std::runtime_error(p.string());
        s.exceptions(std::ios::failbit|std::ios::badbit);
    }
public:
    Recorder(const fs::path &path,const Frame &f):dir(path),count(f.count),width(f.width),
        height(f.height),hw(f.hw),sw(f.sw) {
        if (!fs::create_directories(dir)) throw std::runtime_error("Directory exists");
        for(int i=1;i<=count;++i) fs::create_directory(dir/("cam"+std::to_string(i)));
        fs::create_directory(dir/"imu");
        open(frames,dir/"frames.csv");
        frames<<"image_key,device_ts,width,height,cameras,hardware,software,fpga_oriented,imu_count\n";
        open(imu,dir/"imu"/"imu.csv");
        pps.reset(new PpsCsv((dir/"pps_sensor_time.csv").string()));
        if (!pps->Flush()) throw std::runtime_error("Cannot create PPS CSV");
    }
    void write(const Frame &f) {
        if(f.width!=width||f.height!=height||f.count!=count||f.hw!=hw||f.sw!=sw ||
           f.raw.size()!=size_t(width)*height*f.physicalLanes) throw std::runtime_error("Stream changed");
        std::string key=std::to_string(std::llround(f.time.device_ts*10000)*100000);
        std::vector<uint8_t> plane(width*height);
        for(int i=0;i<count;++i) {
            const bool flip=i<2 && IsAr0234FamilyHardware(hw) && !f.oriented;
            for(int j=0;j<width*height;++j) {
                int source=(i<2 && j>=width*(height-1)) ? j-2*width : j;
                plane[flip ? width*height-1-j : j]=f.raw[source*f.physicalLanes+i];
            }
            std::ofstream out;
            open(out, dir/("cam"+std::to_string(i+1))/(key+".pgm"));
            out<<"P5\n"<<width<<" "<<height<<"\n255\n";
            out.write(reinterpret_cast<const char*>(plane.data()),plane.size());
            out.close();
        }
        pps->Image(key,f.time);
        for(const auto &m:f.imu) {
            imu<<std::fixed<<std::setprecision(4)<<m.time.device_ts<<std::setprecision(8);
            for(double v:m.gyro) imu<<','<<v;
            for(double v:m.acc) imu<<','<<v;
            imu<<'\n';
            pps->Imu(m.time);
        }
        imu.flush();
        if(!pps->Flush()) throw std::runtime_error("PPS write failed");
        frames<<key<<','<<std::fixed<<std::setprecision(4)<<f.time.device_ts<<','<<width<<','<<height
              <<','<<count<<','<<hw<<','<<sw<<','<<int(f.oriented)<<','<<f.imu.size()<<std::endl;
    }
};
}}
