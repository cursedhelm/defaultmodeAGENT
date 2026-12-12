import {api,operation,el,button,toolbar,heading,select,input,check,notice,query} from './ui.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/viz`;let data=null,selected=null,connections=[],searchHits=[],hitIndex=-1,sequence=0;
  let zoom=1,center=[0,0],range=1,drag=null,lastPick=[],pickIndex=0;
  const method=select(['lsa','pca','umap'],'lsa'),owner=select([{id:'',label:'All owners'}]);
  const context=check('Context',false,()=>scope()),themes=check('Themes',true,()=>draw()),extended=check('Extended',false,()=>selected!==null&&inspect(selected));
  const search=input('',{type:'search',placeholder:'Search or #memory-id','aria-label':'Search graph'}),status=el('span',{class:'small muted'});
  const canvas=el('canvas',{tabIndex:0,'aria-label':'Memory map. Arrow keys pan; plus and minus zoom; Enter inspects selection.'});
  const inspector=el('div',{class:'panel-body scroll'},el('p',{class:'muted'},'Select a node.'));
  root.append(heading('Viz',ctx.agent),toolbar(method,owner,context.label,themes.label,extended.label,
    button('Refresh State',()=>build(true,false)),button('Rebuild Map',()=>build(false,true))),
    toolbar(search,button('Find',find),button('Next',nextHit),button('Focus',()=>focus()),button('Reset',()=>{zoom=1;center=[0,0];draw();})),status,
    el('div',{class:'split viz-layout'},el('div',{class:'canvas-wrap'},canvas),el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'Memory / connections')),inspector)));
  function fit(){if(!data?.nodes.length)return;const xs=data.nodes.map(n=>n.x).sort((a,b)=>a-b),ys=data.nodes.map(n=>n.y).sort((a,b)=>a-b),at=(v,p)=>v[Math.floor((v.length-1)*p)];
    const lo=[at(xs,.02),at(ys,.02)],hi=[at(xs,.98),at(ys,.98)];center=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2];range=Math.max(hi[0]-lo[0],hi[1]-lo[1],.01);zoom=1;}
  function scale(){return Math.min(canvas.clientWidth,canvas.clientHeight)*.85/range*zoom;}
  function point(node){const s=scale();return[(node.x-center[0])*s+canvas.clientWidth/2,(node.y-center[1])*s+canvas.clientHeight/2];}
  function draw(){
    const ratio=devicePixelRatio||1;canvas.width=Math.round(canvas.clientWidth*ratio);canvas.height=Math.round(canvas.clientHeight*ratio);
    const g=canvas.getContext('2d');g.scale(ratio,ratio);const css=getComputedStyle(document.documentElement);const ink=css.getPropertyValue('--ink').trim(),paper=css.getPropertyValue('--paper').trim();
    g.fillStyle=paper;g.fillRect(0,0,canvas.clientWidth,canvas.clientHeight);if(!data)return;
    const source=data.nodes.find(n=>n.id===selected);if(source){const p=point(source);g.strokeStyle=ink;g.globalAlpha=.45;
      for(const edge of connections){const n=data.nodes.find(n=>n.id===edge.id);if(!n)continue;const q=point(n);g.beginPath();g.moveTo(...p);g.lineTo(...q);g.stroke();}g.globalAlpha=1;}
    for(const node of data.nodes){const [x,y]=point(node);if(x<0||y<0||x>canvas.clientWidth||y>canvas.clientHeight)continue;
      g.globalAlpha=node.context?.2:.85;g.strokeStyle=ink;g.fillStyle=ink;const size=node.id===selected?5:Math.min(3,1.2+Math.log1p(node.strength)/4);
      if(themes.node.checked&&node.themed){g.save();g.translate(x,y);g.rotate(Math.PI/4);g.strokeRect(-size,-size,size*2,size*2);g.restore();}
      else{g.beginPath();g.arc(x,y,size,0,Math.PI*2);g.fill();}
      if(node.id===selected){g.globalAlpha=1;g.lineWidth=1;g.strokeRect(x-8,y-8,16,16);}
    }g.globalAlpha=1;
  }
  async function build(refresh=false,rebuild=false){const seq=++sequence;status.textContent='building projection…';
    await operation(await api(base+'/build?'+query({method:method.value,refresh,rebuild}),{method:'POST'}));if(seq!==sequence||!ctx.current())return;
    await scope();fit();draw();}
  async function scope(){data=await api(base+'?'+query({method:method.value,owner:owner.value,context:context.node.checked}));if(!ctx.current())return;
    const value=owner.value;owner.replaceChildren(el('option',{value:''},'All owners'),...data.users.map(user=>el('option',{value:user},user)));owner.value=value;
    status.textContent=`${data.shown.toLocaleString()} / ${data.total.toLocaleString()} nodes · ${data.source}${data.shown<data.total?' · sampled':''}`;draw();}
  async function inspect(mid){selected=mid;const result=await api(base+'/nodes/'+mid+'?'+query({owner:owner.value,extended:extended.node.checked,method:method.value}));if(!ctx.current()||selected!==mid)return;
    connections=result.connections;
    if(!data.nodes.some(n=>n.id===mid)&&result.position)data.nodes.push({id:mid,...result.position,strength:result.node.strength,themed:!!result.node.themes?.length});
    inspector.replaceChildren(el('div',{class:'node-title'},'#'+mid),el('p',{class:'small muted'},result.node.user_id??'—'),el('pre',{},result.node.text),
      el('p',{class:'small muted'},result.node.themes?.join(' / ')??''),el('h2',{},'Connections'),...connections.map(edge=>el('div',{class:'connection-row',tabIndex:0,onclick:async()=>{await inspect(edge.id);focus();}},
        el('div',{class:'row-meta'},'#'+edge.id,edge.score.toFixed(3)),el('div',{class:'small'},edge.terms.join(' · ')),el('div',{class:'preview'},edge.node.text))));draw();}
  function focus(){const node=data?.nodes.find(n=>n.id===selected);if(node){center=[node.x,node.y];zoom=Math.max(zoom,2);draw();}}
  async function find(){searchHits=await api(base+'/search?'+query({q:search.value,owner:owner.value}));hitIndex=-1;status.textContent=`${searchHits.length} matches`;await nextHit();}
  async function nextHit(){if(!searchHits.length)return;hitIndex=(hitIndex+1)%searchHits.length;await inspect(searchHits[hitIndex].mid);focus();}
  method.onchange=()=>build().catch(error=>notice(error.message,true));owner.onchange=()=>scope().catch(error=>notice(error.message,true));
  search.onkeydown=event=>{if(event.key==='Enter')find().catch(error=>notice(error.message,true));};
  canvas.onpointerdown=event=>{canvas.focus();canvas.setPointerCapture(event.pointerId);drag={x:event.offsetX,y:event.offsetY,start:[...center],moved:false};};
  canvas.onpointermove=event=>{if(!drag)return;const dx=event.offsetX-drag.x,dy=event.offsetY-drag.y;if(Math.hypot(dx,dy)>3)drag.moved=true;if(drag.moved){center=[drag.start[0]-dx/scale(),drag.start[1]-dy/scale()];draw();}};
  canvas.onpointerup=event=>{if(drag&&!drag.moved&&data){const hits=data.nodes.map(node=>({node,p:point(node)})).filter(v=>Math.hypot(v.p[0]-event.offsetX,v.p[1]-event.offsetY)<10).map(v=>v.node.id);
    if(JSON.stringify(hits)===JSON.stringify(lastPick))pickIndex=(pickIndex+1)%Math.max(1,hits.length);else{lastPick=hits;pickIndex=0;}if(hits.length)inspect(hits[pickIndex]).catch(error=>notice(error.message,true));}drag=null;};
  canvas.onwheel=event=>{event.preventDefault();zoom=Math.max(.1,Math.min(100,zoom*(event.deltaY<0?1.15:1/1.15)));draw();};
  canvas.onkeydown=event=>{const key=event.key.toLowerCase();
    if(['arrowleft','arrowright','arrowup','arrowdown','+','-','=','f','enter','[',']','n','p','w','a','s','d'].includes(key))event.preventDefault();
    if(['+','='].includes(key))zoom*=1.2;else if(key==='-')zoom/=1.2;
    else if(key==='f')focus();else if(key==='enter'&&selected!==null)inspect(selected);
    else if(['[',']'].includes(key)&&lastPick.length){pickIndex=(pickIndex+(key===']'?1:-1)+lastPick.length)%lastPick.length;inspect(lastPick[pickIndex]);}
    else if(['n','p'].includes(key)&&connections.length){inspect(key==='n'?connections[0].id:connections.at(-1).id).then(focus);}
    else if(['w','a','s','d'].includes(key)&&data?.nodes.length){const node=data.nodes.find(n=>n.id===selected)??data.nodes[0],dx=key==='a'?-1:key==='d'?1:0,dy=key==='w'?-1:key==='s'?1:0;
      const candidates=data.nodes.filter(n=>n.id!==node.id&&((n.x-node.x)*dx+(n.y-node.y)*dy)>0).sort((a,b)=>Math.hypot(a.x-node.x,a.y-node.y)-Math.hypot(b.x-node.x,b.y-node.y));if(candidates.length)inspect(candidates[0].id);}
    else {const delta=range/zoom*.12;if(key==='arrowleft')center[0]-=delta;if(key==='arrowright')center[0]+=delta;if(key==='arrowup')center[1]-=delta;if(key==='arrowdown')center[1]+=delta;}draw();};
  const resize=new ResizeObserver(draw);resize.observe(canvas);window.addEventListener('themechange',draw);
  try{await build();}catch(error){notice(error.message,true);status.textContent=error.message;}
  return()=>{sequence++;resize.disconnect();window.removeEventListener('themechange',draw);};
}
