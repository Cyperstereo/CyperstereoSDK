#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../ios/Recorder.hpp"
#include <cassert>
#include <iostream>
#include <chrono>
using namespace cyperstereo::mobile;
std::string load(const fs::path &p) {
    std::ifstream s(p,std::ios::binary);
    return {std::istreambuf_iterator<char>(s),std::istreambuf_iterator<char>()};
}
int main() try {
    auto base=fs::temp_directory_path()/("cyper-ios-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    assert(!lanes(640,480));
    for(int h:{1024,1080,1200}) for(int n:{2,4}) for(int swap:{0,1}){
        int hw=h==1024?2:3, width=h==1024?1280:h==1080?1920:1600;
        int w=width*n/2,stride=w*2+32;
        std::vector<uint8_t> buf(stride*h);
        auto set=[&](int j,int v){buf[j^swap]=uint8_t(v);};
        for(int y=0;y<h;++y) for(int x=0;x<w*2;++x) set(y*stride+x,50+x%n);
        auto word=[&](int c,int v){int j=(h-1)*stride+c*n;set(j,v);set(j+1,v>>8);};
        Decoder d; Frame f;
        auto read=[&]{return d.read(buf.data(),buf.size(),w,h,stride,swap,f);};
        assert(read());
        assert(d.read(buf.data(),16,w,h,stride,swap,f));
        for(int i=0;i<width;++i) word(i,0);
        word(0,hw);word(1,7);word(4,5);word(9,5461);
        word(125,0xf11f);word(148,0xb503);word(150,100);word(152,42);word(1026,0xb601);
        word(1027,100<<8);word(1028,27);
        for(int i=0;i<3;++i) {
            word(3,333*i);word(5,333*i);word(6,5);
            assert(!read());assert(f.count==n&&f.width==width&&f.imu.size()==1);
            assert(f.time.valid==(i==2));
        }
        assert(f.time.ns==100000004200LL&&f.imu[0].time.ns==100000002700LL);
        assert(std::abs(f.imu[0].acc[2]-9.7887)<0.002);
        assert(f.rgb(0).size()==size_t(width*h*3/4));
        auto dir=base/(std::to_string(h)+std::to_string(n)+std::to_string(swap));
        {Recorder out(dir,f);out.write(f);}
        for(int i=0;i<n;++i){
            auto raw=load(dir/("cam"+std::to_string(i+1))/"5066600000.pgm");
            assert(raw.size()>size_t(width*h)&&raw[raw.size()-width*h]==50+i);
            if(i<2)assert(raw.back()==50+i);
        }
        assert(load(dir/"pps_sensor_time.csv").find("100000002700,1,1,1")!=std::string::npos);
        assert(load(dir/"imu"/"imu.csv").find("5.0666,")==0);
        if (n==4) {
            f.count=3;
            assert(f.rgb(2).size()==size_t(width*h*3/4)&&f.rgb(3).empty());
            {Recorder out(dir/"triple",f);out.write(f);}
            assert(!fs::exists(dir/"triple"/"cam4"));
            assert(load(dir/"triple"/"cam3"/"5066600000.pgm").back()==52);
        }
        assert(read()); // duplicate
    }
    fs::remove_all(base);
    std::cout<<"PASS 12 native layouts, padding, truncation, timestamps, IMU, PPS, files\n";
}
catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
