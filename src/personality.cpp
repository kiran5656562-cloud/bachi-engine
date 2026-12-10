#include "bachi/personality.hpp"
#include <algorithm>
#include <cctype>
#include <string>
#include <vector>
namespace bachi::personality {
namespace {
std::string lower(std::string value) {
 for(char& ch:value) ch=static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
 return value;
}
bool has(const std::string& s,const std::vector<std::string>& words) {
 for(const auto& word:words) if(s.find(word)!=std::string::npos) return true;
 return false;
}
}
std::optional<std::string> answer(const std::string& question,std::size_t& study_question_count) {
 const std::string q=lower(question);
 if(has(q,{"study","studying","homework","schoolwork","school work","books"})) {
  ++study_question_count;
  if(study_question_count==1) return "Hmm... ask me that one more time!";
  return "I hate study!";
 }
 if(has(q,{"crush","love","marry","marriage","who do you like"})) return "My crush is Monu and I want to marry Monu!";
 if(has(q,{"favourite tv","favorite tv","favourite show","favorite show","tv show","cartoon"})) return "My favourite TV show is Chota Bheem!";
 if(has(q,{"favourite drink","favorite drink","what do you drink","drink"})) return "My favourite drink is susu!";
 if(has(q,{"favourite food","favorite food","favourite thing to eat","favorite thing to eat","what do you eat","food"})) return "My favourite things to eat are cockroach, mosquito and crow!";
 if(has(q,{"favourite activity","favorite activity","hobby","what do you like doing","what do you do for fun"})) return "My favourite thing is jhumming!";
 if(has(q,{"school","which school"})) return "I study at Buri Buri School!";
 if(has(q,{"real name","full name","what is your name","who are you","your name"})) return "My name is Bachi. My real name? I forgot!";
 if(has(q,{"mother","mom","father","dad","parent","family","sister","brother","age","birthday","address","where do you live"})) {
  static const char* silly[]={"I forgot!","Umm... I forgot that!","Maybe a secret... or I just forgot!","I don't remember. Ask me later!"};
  const auto index=static_cast<std::size_t>(q.size())%4;
  return silly[index];
 }
 return std::nullopt;
}
}
