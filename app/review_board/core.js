'use strict';
(function(root) {
  const sample = typeof module !== 'undefined' && module.exports ? require('./sample.js') : root.VoCReviewSample;
  const prefix = 'voclens:review-board:' + sample.id + ':';
  const reviews = new Map(sample.reviews.map(r => [r.id, r]));
  const topics = sample.topics.map(t => t.id);
  const validText = x => typeof x === 'string' && x.trim().length > 0 && x.length <= 1000;
  function validate(e) {
    if (!e || typeof e.id !== 'string' || !e.id || !Number.isSafeInteger(e.at) || e.at < 0) throw Error('기록 형식을 확인할 수 없습니다.');
    if (e.kind === 'review') {
      if (!reviews.has(e.reviewId) || !['include','exclude'].includes(e.choice) || !validText(e.reason)) throw Error('리뷰 판단과 이유를 확인해 주세요.');
    } else if (e.kind === 'task') {
      if (!topics.includes(e.topic) || !['priority','hold'].includes(e.choice) || !validText(e.action) || !validText(e.reason) || !Array.isArray(e.evidence)) throw Error('과제의 조치와 판단 이유를 확인해 주세요.');
    } else throw Error('알 수 없는 기록입니다.');
  }
  function topicState(events, topic) {
    const rows = sample.reviews.filter(r => r.topic === topic).map(r => ({...r, review: [...events].reverse().find(e => e.kind === 'review' && e.reviewId === r.id) || null}));
    const included = rows.filter(r => r.review?.choice === 'include').length;
    const excluded = rows.filter(r => r.review?.choice === 'exclude').length;
    const evidence = rows.map(r => r.review?.id || null);
    const task = [...events].reverse().find(e => e.kind === 'task' && e.topic === topic) || null;
    return {rows, included, excluded, pending:rows.length-included-excluded, evidence, task,
      stale: Boolean(task && JSON.stringify(task.evidence) !== JSON.stringify(evidence))};
  }
  function checkTask(events, e) {
    const s = topicState(events, e.topic);
    if (s.pending) throw Error('이 유형의 리뷰를 모두 검토한 뒤 과제를 저장해 주세요.');
    if (e.choice === 'priority' && !s.included) throw Error('유지한 근거가 없어 우선 개선으로 저장할 수 없습니다.');
    if (JSON.stringify(e.evidence) !== JSON.stringify(s.evidence)) throw Error('검토 근거가 변경됐습니다. 다시 불러온 뒤 판단해 주세요.');
  }
  function read(storage) {
    const events = [];
    for (let i=0; i<storage.length; i++) {
      const key = storage.key(i);
      if (!key?.startsWith(prefix)) continue;
      const e = JSON.parse(storage.getItem(key)); validate(e);
      if (key !== prefix + e.id) throw Error('기록 식별자가 맞지 않습니다.');
      events.push(e);
    }
    events.sort((a,b) => a.at-b.at || a.id.localeCompare(b.id));
    // 저장 당시 근거를 검산한다. 손상된 이력을 정상/빈 상태로 바꾸지 않는다.
    const past = [];
    for (const e of events) { if (e.kind === 'task') checkTask(past,e); past.push(e); }
    return events;
  }
  const version = events => events.map(e => e.id).join('|');
  function save(storage, draft, expected, id, now) {
    const events = read(storage);
    if (version(events) !== expected) throw Error('다른 화면에서 기록이 변경됐습니다. 다시 불러온 뒤 판단해 주세요.');
    const e = {...draft, id, at:Math.max(now, (events.at(-1)?.at || 0)+1)};
    validate(e);
    if (events.some(old => old.id === id)) throw Error('이미 저장된 기록입니다.');
    if (e.kind === 'task') checkTask(events, e);
    storage.setItem(prefix + id, JSON.stringify(e));
    return e;
  }
  const api = {sample, prefix, topicState, read, version, save};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.VoCReview = api;
})(globalThis);
