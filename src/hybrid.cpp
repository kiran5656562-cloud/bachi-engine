#include "bachi/hybrid.hpp"
#include "bachi/attention.hpp"
#include "bachi/matrix_state.hpp"
#include "bachi/positional_encoding.hpp"
#include <cmath>
#include <vector>
namespace bachi::nn {
bool hybrid_sequence_mixer(const Tensor& query,const Tensor& key,const Tensor& value,
 const Tensor& rq,const Tensor& rk,const Tensor& rv,const Tensor& decay,const Tensor& beta,
 const Tensor& initial_state,Tensor& output,std::size_t window_size,std::size_t position_offset) {
 if(query.shape().size()!=3||key.shape().size()!=3||value.shape().size()!=3||
    query.shape()[0]!=key.shape()[0]||query.shape()[0]!=value.shape()[0])return false;
 const std::size_t sequence=query.shape()[0],hidden=query.shape()[1]*query.shape()[2];
 if(sequence==0||hidden==0||hidden>Tensor::kMaxElements/sequence||rv.shape().size()!=2||
    rv.shape()[0]!=sequence||rv.shape()[1]!=hidden)return false;
 Tensor rotated_q,rotated_k,attention,recurrent,final_state;
 if(!apply_rotary_embedding(query,rotated_q,position_offset)||
    !apply_rotary_embedding(key,rotated_k,position_offset)||
    !grouped_query_attention(rotated_q,rotated_k,value,attention,true,window_size)||
    !gated_matrix_state_recurrence(rq,rk,rv,decay,beta,initial_state,recurrent,final_state)||
    attention.shape()!=std::vector<std::size_t>({sequence,query.shape()[1],query.shape()[2]})||
    recurrent.shape()!=std::vector<std::size_t>({sequence,hidden}))return false;
 std::vector<float> combined(sequence*hidden);
 for(std::size_t t=0;t<sequence;++t)for(std::size_t h=0;h<hidden;++h) {
  const float sum=attention.values()[t*hidden+h]+recurrent.values()[t*hidden+h];
  if(!std::isfinite(sum))return false;
  combined[t*hidden+h]=sum;
 }
 return Tensor::from_data({sequence,hidden},combined,output);
}
}
