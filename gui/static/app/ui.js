export function el(tag, attributes={}, ...children) {
  const node=document.createElement(tag);
  for (const [key,value] of Object.entries(attributes)) {
    if(value===undefined||value===null) continue;
    if(key.startsWith('on')) node.addEventListener(key.slice(2),value);
    else if(key==='class') node.className=value;
    else if(['value','checked','disabled','readOnly','hidden','tabIndex'].includes(key)) node[key]=value;
    else node.setAttribute(key,String(value));
  }
  node.append(...children.flat(Infinity).filter(v=>v!==null&&v!==undefined).map(v=>v instanceof Node?v:document.createTextNode(String(v))));
  return node;
}
export const button=(label,action,kind='')=>el('button',{type:'button',class:kind,onclick:async event=>{
  const node=event.currentTarget, original=node.textContent;if(node.disabled||node.dataset.busy==='true')return;
  node.dataset.busy='true';node.setAttribute('aria-busy','true');
  try { await action(event); } catch(error) { notice(error.message,true); }
  finally { delete node.dataset.busy;node.setAttribute('aria-busy','false');node.textContent=original; }
}},label);
export const field=(label,input,description='')=>el('label',{class:'field',title:description},el('span',{},label),input);
export const panel=(title,...body)=>el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},title)),el('div',{class:'panel-body'},...body));
export const toolbar=(...items)=>el('div',{class:'toolbar'},...items);
export const heading=(title,extra='')=>el('div',{class:'page-heading'},el('h1',{},title),typeof extra==='string'?el('span',{class:'small muted'},extra):extra);
export function select(items,value='',change=()=>{}) {
  const node=el('select',{});
  node.append(...items.map(item=>typeof item==='string'?el('option',{value:item},item):el('option',{value:item.id,disabled:item.disabled},item.label??item.id)));
  node.value=value;node.addEventListener('change',()=>change(node.value));return node;
}
export const input=(value='',attributes={})=>el('input',{type:'text',value,...attributes});
export const check=(label,checked=false,change=()=>{})=>{
  const node=el('input',{type:'checkbox',checked,onchange:event=>change(event.target.checked)});
  return {node,label:el('label',{class:'inline'},node,label)};
};
export function notice(message,error=false) {
  const node=document.querySelector('#notice');node.textContent=message;node.dataset.error=String(error);
}
let token='';
export function setToken(value){token=value;}
export async function api(path,options={}) {
  const headers={...options.headers};let body=options.body;
  if(body!==undefined&&!(body instanceof Blob)&&!(body instanceof ArrayBuffer)) {
    headers['Content-Type']='application/json';body=JSON.stringify(body);
  }
  if(options.method&&options.method!=='GET') headers['X-Web-Token']=token;
  const response=await fetch(path,{...options,body,headers,credentials:'same-origin'});
  const data=await response.json().catch(()=>null);
  if(!response.ok) throw new Error(typeof data?.detail==='string'?data.detail:JSON.stringify(data?.detail??response.statusText));
  return data;
}
export async function operation(receipt) {
  if(receipt.status==='interrupted') throw new Error('Previous request was interrupted; review its outcome before sending again');
  let state=receipt;
  while(['queued','running','accepted'].includes(state.status)) {
    notice(`${state.label??'Operation'} · ${state.status}${state.started?' · '+Math.floor(Date.now()/1000-state.started)+'s':''}`);
    await new Promise(resolve=>setTimeout(resolve,1000));
    state=await api('/api/operations/'+encodeURIComponent(receipt.id??receipt.operation_id));
  }
  if(state.status!=='succeeded') throw new Error(state.error??state.status);
  notice(`${state.label} · complete${state.elapsed?' · '+state.elapsed+'s':''}`);
  return state.result;
}
export const query=values=>new URLSearchParams(Object.fromEntries(Object.entries(values).filter(([,value])=>value!==''&&value!==null&&value!==undefined))).toString();
export const pretty=value=>JSON.stringify(value,null,2);
export function readableError(error,node){node.replaceChildren(el('div',{class:'error-list'},error.message));notice(error.message,true);}
export function observe(ctx,listener){ctx.bus.addEventListener('update',listener);return()=>ctx.bus.removeEventListener('update',listener);}
export function id(){return crypto.randomUUID().replaceAll('-','');}
export function progressBar(fraction,left,right){
  const fill=el('div',{class:'progress-fill'});fill.style.width=`${Math.round(Math.max(0,Math.min(1,fraction))*100)}%`;
  return el('div',{class:'progress'},el('div',{class:'progress-line'},el('span',{},left),el('span',{class:'small muted'},right)),
    el('div',{class:'progress-track',role:'progressbar','aria-valuemin':0,'aria-valuemax':100,'aria-valuenow':Math.round(fraction*100)},fill));
}
