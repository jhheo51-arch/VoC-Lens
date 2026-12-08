const test = require('node:test');
const assert = require('node:assert/strict');
const core = require('../app/review_board/core.js');
function storage() { const m = new Map(); return {get length(){return m.size;},key:i=>[...m.keys()][i],getItem:k=>m.get(k)??null,setItem:(k,v)=>m.set(k,v)}; }
let serial=0;
const save = (s,d) => core.save(s,d,core.version(core.read(s)),'e'+(++serial),serial);
function reviewed() {
  const s=storage();
  for(const id of ['R01','R02','R03']) save(s,{kind:'review',reviewId:id,choice:id==='R02'?'exclude':'include',reason:id==='R02'?'실제 지연이 아닌 걱정 표현':'실제 기다린 상황'});
  return s;
}
function task(s, choice='priority') {
  return {kind:'task',topic:'delay',choice,action:'도착 시간 안내 개선',reason:'검토 근거로 개선 선정',evidence:core.topicState(core.read(s),'delay').evidence};
}
test('고유 가상 리뷰 9건과 분류 근거가 있다',()=>{
  assert.equal(new Set(core.sample.reviews.map(r=>r.id)).size,9);
  for(const r of core.sample.reviews) assert.ok(r.text.includes(r.cue));
});
test('미검토를 유지로 집계하지 않는다',()=>{
  const state=core.topicState([], 'delay'); assert.equal(state.pending,3);assert.equal(state.included,0);
});
test('오분류 제외는 사람 집계만 바꾸며 원본 9건을 보존한다',()=>{
  const s=reviewed(),state=core.topicState(core.read(s),'delay');
  assert.equal(state.included,2);assert.equal(state.excluded,1);assert.equal(state.pending,0);
  assert.equal(core.sample.reviews.length,9);assert.equal(state.rows[1].text,core.sample.reviews[1].text);
});
test('미검토가 남아 있으면 과제를 저장하지 않는다',()=>{
  const s=storage();assert.throws(()=>save(s,task(s)),/모두 검토/);assert.equal(s.length,0);
});
test('과제와 조치, 이유 및 당시 근거를 재조회한다',()=>{
  const s=reviewed();save(s,task(s));const state=core.topicState(core.read(s),'delay');
  assert.equal(state.task.action,'도착 시간 안내 개선');assert.equal(state.task.evidence.length,3);assert.equal(state.stale,false);
});
test('제외를 복원해도 과거 이유와 과제 근거는 바뀌지 않고 재검토를 요구한다',()=>{
  const s=reviewed();const old=save(s,task(s));
  save(s,{kind:'review',reviewId:'R02',choice:'include',reason:'새 판단 근거'});
  const events=core.read(s), state=core.topicState(events,'delay');
  assert.equal(state.stale,true);assert.equal(state.included,3);assert.deepEqual(state.task.evidence,old.evidence);
  assert.equal(events.find(e=>e.id===old.evidence[1]).reason,'실제 지연이 아닌 걱정 표현');
  save(s,task(s,'hold'));assert.equal(core.topicState(core.read(s),'delay').stale,false);
});
test('유지 근거가 0건이면 우선 개선은 막고 보류는 저장한다',()=>{
  const s=storage();for(const id of ['R01','R02','R03'])save(s,{kind:'review',reviewId:id,choice:'exclude',reason:'실습 제외'});
  assert.throws(()=>save(s,task(s)),/유지한 근거/);save(s,task(s,'hold'));assert.equal(core.topicState(core.read(s),'delay').task.choice,'hold');
});
test('다른 유형의 판단이 기존 과제 근거를 변경하지 않는다',()=>{
  const s=reviewed();save(s,task(s));save(s,{kind:'review',reviewId:'R04',choice:'include',reason:'누락 근거'});
  assert.equal(core.topicState(core.read(s),'delay').stale,false);
});
test('공백 이유와 조치는 저장하지 않는다',()=>{
  const s=reviewed();assert.throws(()=>save(s,{...task(s),action:' '}));
  assert.throws(()=>save(s,{kind:'review',reviewId:'R01',choice:'exclude',reason:' '}));assert.equal(s.length,3);
});
test('다른 창의 최신 기록을 오래된 판단으로 덮어쓰지 않는다',()=>{
  const s=reviewed(), draft=task(s), old=core.version(core.read(s));
  save(s,{kind:'review',reviewId:'R03',choice:'exclude',reason:'다른 창 판단'});
  assert.throws(()=>core.save(s,draft,old,'stale',100),/다른 화면/);assert.equal(s.length,4);
});
test('손상된 기록과 다른 유형의 근거를 정상으로 읽지 않는다',()=>{
  const s=reviewed();s.setItem(core.prefix+'bad','{');assert.throws(()=>core.read(s));
  const t=reviewed();assert.throws(()=>save(t,{...task(t),evidence:['bad','bad','bad']}));
});
test('저장 실패와 중복 식별자는 이전 기록을 보존한다',()=>{
  const s=reviewed(), before=core.read(s);const id=before[0].id;
  assert.throws(()=>core.save(s,task(s),core.version(before),id,100),/이미 저장/);
  s.setItem=()=>{throw Error('quota');};assert.throws(()=>save(s,task(s)),/quota/);assert.deepEqual(core.read(s),before);
});
