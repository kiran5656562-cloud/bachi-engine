#include "bachi/rnn.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>
int main(){
 using bachi::training::TinyRnnModel;
 TinyRnnModel m;if(!TinyRnnModel::create(8,8,1234,m))return 1;
 const std::vector<std::size_t> seq={1,2,3,1,2,3,1,2,3,1,2,3};float loss=0,first=0;
 for(int i=0;i<120;++i){if(!m.train_step(seq,loss)||!std::isfinite(loss))return 2;if(i==0)first=loss;}
 if(!(loss<first)){std::fprintf(stderr,"RNN loss did not fall: %f -> %f\n",first,loss);return 3;}
 std::vector<float> a;if(!m.predict_next({1,2,3,1,2},a)||a.size()!=8)return 4;
 const auto path=std::filesystem::temp_directory_path()/"bachi-rnn-test.brnn";
 if(!m.save_weights(path)) return 5;
 TinyRnnModel restored;
 if(!restored.load_weights(path)) return 6;
 std::vector<float> b;if(!restored.predict_next({1,2,3,1,2},b)||a!=b)return 7;
 std::filesystem::remove(path);
 std::puts("ALL BACHI RNN TESTS PASSED.");
 return 0;
}
