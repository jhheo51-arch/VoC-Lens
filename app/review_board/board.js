'use strict';
(() => {
  const core = window.VoCReview, {sample} = core;
  const $ = id => document.getElementById(id);
  const node = (tag, text, cls='') => Object.assign(document.createElement(tag), {textContent:text, className:cls});
  const reviewLabel = choice => choice === 'include' ? '근거로 유지' : '분류에서 제외';
  const taskLabel = choice => choice === 'priority' ? '우선 개선' : '보류';
  const date = at => new Date(at).toLocaleString('ko-KR');
  let events = [], topic = sample.topics[0].id, selected = '', expected = '';
  function status(text, error=false) { $('status').textContent=text; $('status').className=error?'error':''; }
  function fail(error) {
    status('저장 또는 조회를 완료하지 못했습니다. '+error.message+' 기존 기록을 삭제하지 않았습니다. 저장 기록 다시 불러오기를 시도하세요.', true);
    $('review-fields').disabled=true; $('task-fields').disabled=true;
    $('counts').textContent='검토 현황 조회 불가';
    $('saved-tasks').replaceChildren(node('p','저장한 과제를 확인할 수 없습니다.'));
    $('topics').replaceChildren(); $('history').replaceChildren(); $('evidence-list').replaceChildren();
    $('review-saved').textContent='저장 상태를 확인할 수 없습니다.';
  }
  function safely(action) {try {action();} catch(e) {fail(e);} }
  function fillReview() {
    const s=core.topicState(events,topic), row=s.rows.find(r=>r.id===selected);
    $('source-id').textContent=row.id+' / 가상 리뷰';
    $('source-text').textContent=row.text;
    $('source-topic').textContent=sample.topics.find(t=>t.id===topic).label;
    $('source-cue').textContent='“'+row.cue+'”';
    $('source-basis').textContent=row.basis;
    $('review-choice').value=row.review?.choice||'';
    $('review-reason').value=row.review?.reason||'';
    $('review-saved').textContent=row.review ? '저장된 사람 판단: '+reviewLabel(row.review.choice)+'\n'+row.review.reason+'\n'+date(row.review.at) : '사람의 검토: 미검토';
  }
  function snapshot(task) {
    const box=node('div','');
    const linked=task.evidence.map(id=>events.find(e=>e.id===id));
    const included=linked.filter(e=>e.choice==='include').length;
    box.append(node('p','저장 당시 유지 '+included+'건 / 제외 '+(linked.length-included)+'건 / 해당 유형 '+linked.length+'건. 전체 가상 리뷰 '+sample.reviews.length+'건.'));
    for(const e of linked) {
      const r=sample.reviews.find(r=>r.id===e.reviewId);
      box.append(node('p',r.id+' / '+reviewLabel(e.choice)+'\n리뷰: '+r.text+'\n고정 분류 근거: '+r.cue+' / '+r.basis+'\n사람 판단 이유: '+e.reason));
    }
    return box;
  }
  function render(fillTask=true) {
    events=core.read(localStorage); expected=core.version(events);
    const s=core.topicState(events,topic);
    if(!s.rows.some(r=>r.id===selected)) selected=s.rows[0].id;
    $('topics').replaceChildren(...sample.topics.map(t=>{
      const state=core.topicState(events,t.id), b=node('button',t.label+'\n유지 '+state.included+' / 제외 '+state.excluded+' / 미검토 '+state.pending);
      b.type='button';b.setAttribute('aria-pressed',String(t.id===topic));
      b.onclick=()=>safely(()=>{topic=t.id; selected=''; render();status(t.label+' 검토 화면입니다.');});
      return b;
    }));
    $('counts-title').textContent=sample.topics.find(t=>t.id===topic).label+' 검토 현황';
    $('counts').textContent='분류 예시 '+s.rows.length+'건 / 유지 '+s.included+'건 / 제외 '+s.excluded+'건 / 미검토 '+s.pending+'건\n유지 리뷰 비율 '+(s.included/sample.reviews.length*100).toFixed(1)+'% ('+s.included+'/'+sample.reviews.length+'건)';
    $('review-picker').replaceChildren(...s.rows.map(r=>new Option(r.id+' / '+(r.review?reviewLabel(r.review.choice):'미검토'),r.id)));
    $('review-picker').value=selected;
    $('review-fields').disabled=false;
    fillReview();
    $('task-readiness').textContent=s.pending ? '아직 '+s.pending+'건이 미검토입니다. 왼쪽에서 각 리뷰를 확인해 주세요.' : s.stale ? '저장 후 리뷰 판단이 바뀌었습니다. 이전 과제의 근거를 확인하고 다시 저장해 주세요.' : '모든 리뷰를 검토했습니다. 조치와 판단 이유를 저장할 수 있습니다.';
    $('task-fields').disabled=s.pending>0;
    $('evidence-list').replaceChildren(...s.rows.map(r=>node('li',r.id+' / '+(r.review?reviewLabel(r.review.choice)+' / '+r.review.reason:'미검토'))));
    if(fillTask) {
      $('task-choice').value=s.task?.choice||'';
      $('task-action').value=s.task?.action||'';
      $('task-reason').value=s.task?.reason||'';
    }
    $('saved-tasks').replaceChildren();
    for(const t of sample.topics) {
      const state=core.topicState(events,t.id);if(!state.task)continue;
      const task=state.task, card=node('article','', 'task-card');card.dataset.topic=t.id;
      card.append(node('h3',t.label), node('p',taskLabel(task.choice)+' / '+date(task.at),'state'));
      if(state.stale) card.append(node('p','재검토 필요: 저장 당시와 현재의 리뷰 판단이 다릅니다.','stale'));
      card.append(node('p','조치 또는 확인할 일\n'+task.action),node('p','판단 이유\n'+task.reason));
      const detail=node('details','');detail.append(node('summary','저장 당시 검토 근거 펼치기'),snapshot(task));card.append(detail);
      $('saved-tasks').append(card);
    }
    if(!$('saved-tasks').children.length) $('saved-tasks').append(node('p','저장한 과제가 없습니다. 리뷰 검토 후 과제를 저장해 주세요.'));
    const history=events.filter(e=>e.kind==='task'?e.topic===topic:sample.reviews.find(r=>r.id===e.reviewId).topic===topic);
    $('history').replaceChildren(...[...history].reverse().map(e=>{
      const item=node('li',date(e.at)+'\n'+(e.kind==='review'?e.reviewId+' / '+reviewLabel(e.choice)+'\n'+e.reason:taskLabel(e.choice)+'\n조치: '+e.action+'\n판단 이유: '+e.reason));
      if(e.kind==='task'){const detail=node('details','');detail.append(node('summary','이 판단의 당시 근거'),snapshot(e));item.append(detail);}
      return item;
    }));
    if(!history.length) $('history').append(node('li','아직 저장된 검토 이력이 없습니다.'));
  }
  $('review-picker').onchange=()=>safely(()=>{selected=$('review-picker').value;fillReview();});
  $('review-form').onsubmit=e=>{e.preventDefault();
    if(!$('review-reason').value.trim()){status('검토 이유를 입력해 주세요. 공백만 저장할 수 없습니다.',true);$('review-reason').focus();return;}
    safely(()=>{
    core.save(localStorage,{kind:'review',reviewId:selected,choice:$('review-choice').value,reason:$('review-reason').value.trim()},expected,crypto.randomUUID(),Date.now());
    render(false);status(selected+'의 검토 판단과 이유를 저장했습니다.');
  });};
  $('task-form').onsubmit=e=>{e.preventDefault();
    for(const id of ['task-action','task-reason']) if(!$(id).value.trim()){status('조치와 판단 이유를 모두 입력해 주세요. 공백만 저장할 수 없습니다.',true);$(id).focus();return;}
    if($('task-choice').value==='priority'&&!core.topicState(events,topic).included){status('유지한 근거가 없어 우선 개선으로 저장할 수 없습니다. 검토 결과에 맞게 판단해 주세요.',true);return;}
    safely(()=>{
    const s=core.topicState(events,topic);
    core.save(localStorage,{kind:'task',topic,choice:$('task-choice').value,action:$('task-action').value.trim(),reason:$('task-reason').value.trim(),evidence:s.evidence},expected,crypto.randomUUID(),Date.now());
    render();status('과제와 당시 검토 근거를 함께 저장했습니다. 아래 저장한 개선 과제에서 다시 확인할 수 있습니다.');
  });};
  $('reload').onclick=()=>safely(()=>{render();status('저장된 기록을 다시 불러왔습니다.');});
  window.addEventListener('storage',e=>{
    if(!e.key||e.key.startsWith(core.prefix)) {
      $('review-fields').disabled=true;$('task-fields').disabled=true;
      status('다른 창에서 기록이 변경됐습니다. 현재 화면은 이전 상태입니다. 입력 내용을 보관한 후 저장 기록 다시 불러오기를 눌러 주세요.',true);
    }
  });
  safely(()=>{render();status('저장된 기록을 불러왔습니다. 리뷰와 과제의 저장 버튼을 각각 눌러 주세요.');});
})();
