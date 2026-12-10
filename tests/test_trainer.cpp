#include "bachi/trainer.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>
int main() {
 using bachi::training::TinyBigramModel;
 TinyBigramModel model; if(!TinyBigramModel::create(8,4,12345,model))return 1;
 std::vector<float> before; if(!model.predict_next(1,before))return 2;
 float loss=0,first_loss=0; const std::vector<std::size_t> seq={1,2,3,1,2,3,1,2,3};
 for(int i=0;i<40;++i) { if(!model.train_step(seq,loss)||!std::isfinite(loss))return 3; if(i==0)first_loss=loss; }
 if(!(loss<first_loss))return 10;
 if(model.training_steps()!=40||!model.predict_next(1,before))return 4;
 std::vector<float> next; if(!model.predict_next(1,next)||next.size()!=8)return 5;
 const auto path=std::filesystem::temp_directory_path()/"bachi-test-model.bmdl";
 if(!model.save_weights(path))return 6;
 TinyBigramModel loaded; if(!loaded.load_weights(path)||loaded.vocabulary_size()!=8||loaded.hidden_size()!=4)return 7;
 std::vector<float> restored; if(!loaded.predict_next(1,restored)||restored!=next)return 8;
 std::filesystem::remove(path);
 TinyBigramModel invalid; if(!TinyBigramModel::create(1,4,1,invalid))return 9;
 std::puts("ALL BACHI M5 TRAINER TESTS PASSED.");return 0;
}
