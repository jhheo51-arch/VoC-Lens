'use strict';
// 검토 실습을 위해 작성한 가상 리뷰와 고정 분류 예시. 실제 모델의 추론/평가 자료가 아니다.
(function(root) {
  const sample = {
    id: 'synthetic-review-v1',
    topics: [{id:'delay',label:'배달 지연'},{id:'missing',label:'구성품 누락'},{id:'temperature',label:'음식 온도'}],
    reviews: [
      {id:'R01',topic:'delay',text:'예정 시간보다 40분 늦게 도착해서 점심시간을 넘겼어요.',cue:'40분 늦게',basis:'시간 지연 표현을 배달 지연으로 분류한 예시입니다.'},
      {id:'R02',topic:'delay',text:'배달이 늦을까 걱정했는데 예정 시간보다 일찍 도착했어요.',cue:'배달이 늦을까',basis:'지연 단어를 잡고 걱정과 실제 결과를 구분하지 않은 분류 예시입니다.'},
      {id:'R03',topic:'delay',text:'도착 예정 시간이 계속 밀려서 한참 기다렸습니다.',cue:'예정 시간이 계속 밀려서',basis:'도착 시간 변경과 대기 표현을 배달 지연으로 분류한 예시입니다.'},
      {id:'R04',topic:'missing',text:'주문한 음료 두 개 중 한 개가 빠져서 왔어요.',cue:'한 개가 빠져서',basis:'주문 구성품이 빠졌다는 표현을 누락으로 분류한 예시입니다.'},
      {id:'R05',topic:'missing',text:'지난 주문에는 소스가 빠졌지만 이번에는 전부 잘 받았습니다.',cue:'소스가 빠졌지만',basis:'지난 주문의 표현을 이번 주문의 누락으로 분류한 예시입니다.'},
      {id:'R06',topic:'missing',text:'세트에 포함된 반찬이 오지 않아 따로 문의했습니다.',cue:'반찬이 오지 않아',basis:'세트 구성품 미도착을 누락으로 분류한 예시입니다.'},
      {id:'R07',topic:'temperature',text:'따뜻해야 하는 국물이 차갑게 식어서 왔어요.',cue:'차갑게 식어서',basis:'따뜻한 음식의 온도 불만으로 분류한 예시입니다.'},
      {id:'R08',topic:'temperature',text:'냉면이 차갑게 도착해서 시원하게 잘 먹었어요.',cue:'차갑게 도착',basis:'차갑다는 단어만으로 음식 온도 불만으로 분류한 예시입니다.'},
      {id:'R09',topic:'temperature',text:'치킨이 미지근해서 다시 데워 먹었습니다.',cue:'미지근해서 다시 데워',basis:'음식을 다시 데웠다는 표현을 온도 불만으로 분류한 예시입니다.'}
    ]
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = sample;
  else root.VoCReviewSample = sample;
})(globalThis);
