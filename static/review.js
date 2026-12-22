(() => {
  const el = id => document.getElementById(id);
  const {shots, names, threshold, overlay} = JSON.parse(el('source').textContent);
  const film = el('film'), canvas = el('overlay'), ctx = canvas.getContext('2d');
  const colors = ['#d8fc72','#77dbff'];
  const time = t => Math.floor(t/60) + ':' + (Math.floor(t*10)%600/10).toFixed(1).padStart(4,'0');
  let frames=[], fps=10, visible=[], selected=-1, active=-1, buttons=new Map();
  const times=shots.map(s=>Number(s.time));
  function closest(list, t, get){
    let l=0,r=list.length;
    while(l<r){let k=(l+r)>>1;if(get(list[k])<t)l=k+1;else r=k;}
    return l===0 ? 0 : l===list.length || t-get(list[l-1])<=get(list[l])-t ? l-1 : l;
  }
  function nav(){
    const k=visible.indexOf(selected);
    el('prev').disabled=k<=0;
    el('next').disabled=!visible.length || k===visible.length-1;
  }
  function focus(i){
    buttons.get(selected)?.classList.remove('active');
    selected=i;
    const btn=buttons.get(i);
    if(btn){
      btn.classList.add('active');
      const list=el('queue'), b=btn.getBoundingClientRect(), r=list.getBoundingClientRect();
      if(b.top<r.top || b.bottom>r.bottom) list.scrollTop+=b.top-r.top-r.height/2;
    }
    nav();
  }
  function paint(){
    const w=film.videoWidth,h=film.videoHeight,t=film.currentTime;
    if(!w || !h)return;
    if(canvas.width!==w || canvas.height!==h){
      canvas.width=w;canvas.height=h;
      film.style.aspectRatio=w+'/'+h;
    }
    ctx.clearRect(0,0,w,h);
    const idx=closest(times,t,x=>x);
    // Allow rounding at a seek target, but do not announce the shot ahead of play.
    const lag=t-times[idx];
    const hit=lag>=-0.015 && lag<=0.34?shots[idx]:null;
    if(active!==(hit?idx:-1)){
      active=hit?idx:-1;
      if(hit && buttons.has(idx))focus(idx);
      el('now').textContent=hit ? time(times[idx])+' · '+names[hit.pid]+' · '+hit.type : '';
    }
    if(!frames.length || !el('boxes').checked)return;
    const frame=frames[closest(frames,t,a=>a[0])];
    if(Math.abs(t-frame[0])>0.65/fps)return;
    const size=Math.max(13,Math.round(w*.022));
    ctx.font='bold '+size+'px system-ui';
    for(let k=0;k<2;k++){
      const box=frame[k+1];
      if(!box)continue;
      const [x,y,x1,y1]=box, hitting=hit && Number(hit.pid)===k;
      const label=names[k]+(hitting?'  /  '+hit.type.toUpperCase():'');
      ctx.strokeStyle=ctx.fillStyle=colors[k];
      ctx.lineWidth=size*(hitting?.26:.14);
      ctx.strokeRect(x,y,x1-x,y1-y);
      const width=Math.min(w,ctx.measureText(label).width+size);
      const left=Math.max(0,Math.min(w-width,x)), top=Math.max(0,y-1.6*size);
      ctx.fillRect(left,top,width,1.6*size);
      ctx.fillStyle='#09291f';ctx.fillText(label,left+.5*size,top+1.14*size,width-size);
    }
  }
  function go(i){
    if(i===undefined)return;
    film.pause();film.currentTime=times[i];focus(i);paint();
  }
  function filter(){
    const who=el('who').value, kind=el('kind').value, rally=el('rally').value;
    const queue=el('queue');queue.replaceChildren();buttons.clear();visible=[];
    shots.forEach((s,i)=>{
      if((who && s.pid!==who)||(kind && s.type!==kind)||(rally && s.rally!==rally)||
         (el('low').checked && +s.conf>=threshold))return;
      visible.push(i);
      const btn=document.createElement('button');
      const stamp=document.createElement('time'),text=document.createElement('span');
      const detail=document.createElement('small'),score=document.createElement('b');
      stamp.textContent=time(times[i]);
      text.textContent=s.player;
      detail.textContent='R'+s.rally+' · '+s.type+' · '+(+s.near?'near':'far');
      text.append(document.createElement('br'),detail);
      score.textContent=(+s.conf).toFixed(2);
      if(+s.conf<threshold)score.className='flag';
      btn.append(stamp,text,score);btn.onclick=()=>go(i);queue.append(btn);buttons.set(i,btn);
    });
    el('number').textContent=visible.length+' / '+shots.length+' shots';
    if(!visible.length)queue.textContent='No shots match these filters.';
    focus(buttons.has(selected)?selected:-1);
  }
  for(const id of new Set(shots.map(s=>s.rally)))el('rally').add(new Option('Rally '+id,id));
  for(const id of ['who','kind','rally','low'])el(id).onchange=filter;
  el('reset').onclick=()=>{for(const id of ['who','kind','rally'])el(id).value='';el('low').checked=false;filter();};
  el('prev').onclick=()=>go(visible[visible.indexOf(selected)-1]);
  el('next').onclick=()=>go(visible[visible.indexOf(selected)+1]);
  el('boxes').onchange=paint;
  document.querySelectorAll('[data-seek]').forEach(b=>b.onclick=()=>{
    film.pause();film.currentTime=Number(b.dataset.seek);focus(-1);
    film.scrollIntoView({block:'center'});
  });
  film.onerror=()=>{el('issue').textContent='Video unavailable. Check the local file and browser codec support.';};
  film.onloadedmetadata=()=>go(0);
  film.onseeked=paint;
  film.ontimeupdate=paint;
  film.onplay=()=>{function tick(){paint();if(!film.paused)requestAnimationFrame(tick);}tick();};
  filter();
  if(film.readyState>=1)go(0);
  fetch(overlay).then(r=>{if(!r.ok)throw Error();return r.json();}).then(data=>{
    frames=data.frames;fps=data.fps;
    for(const [t,k] of data.changes){
      const jump=document.createElement('button');
      jump.textContent=time(t)+' · near '+names[k];
      jump.onclick=()=>{film.pause();film.currentTime=t;focus(-1);};
      el('changes').append(jump);
    }
    if(!data.changes.length)el('changes').textContent='No side change detected in this segment.';
    paint();
  }).catch(()=>{el('changes').textContent='Tracking overlay unavailable for this record.';});
})();
