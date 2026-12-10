#include "bachi/personality.hpp"
#include <cassert>
#include <string>
int main() {
 std::size_t study_count=0;
 auto a=bachi::personality::answer("What is your name?",study_count);
 assert(a && *a=="My name is Bachi. My real name? I forgot!");
 a=bachi::personality::answer("What is your favourite food?",study_count);
 assert(a && a->find("cockroach")!=std::string::npos);
 a=bachi::personality::answer("What is your crush?",study_count);
 assert(a && a->find("Monu")!=std::string::npos);
 a=bachi::personality::answer("Do you like studying?",study_count);
 assert(a && *a=="Hmm... ask me that one more time!");
 a=bachi::personality::answer("Do you like studying?",study_count);
 assert(a && *a=="I hate study!");
 a=bachi::personality::answer("Tell me a joke",study_count);
 assert(!a);
 return 0;
}
