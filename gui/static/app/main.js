import {api,setToken,el,notice} from './ui.js';
import {mount as launch} from './launch.js';
import {mount as logs} from './logs.js';
import {mount as prompts} from './prompts.js';
import {mount as memory} from './memory.js';
import {mount as viz} from './viz.js';
import {mount as config} from './config.js';
import {mount as chat} from './chat.js';
import {mount as sleep} from './sleep.js';
import {mount as bookshelf} from './bookshelf.js';

const views={launch,logs,prompts,memory,viz,config,chat,sleep,bookshelf};
const bus=new EventTarget();let boot,cleanup=()=>{},generation=0;
const selector=document.querySelector('#agent');
function theme(name){
  document.documentElement.dataset.theme=name;localStorage.setItem('dm-theme',name);
  document.querySelectorAll('#theme-picker button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.theme===name)));
  window.dispatchEvent(new Event('themechange'));
}
document.querySelectorAll('#theme-picker button').forEach(b=>b.onclick=()=>theme(b.dataset.theme));
async function status(){
  if(!selector.value)return;
  try{const state=await api(`/api/agents/${encodeURIComponent(selector.value)}/runtime`);
    const node=document.querySelector('#runtime-state');node.textContent=[state.host,state.state,state.queue?.queued_inference?`${state.queue.queued_inference} queued`:null].filter(Boolean).join(' / ');
  }catch(error){notice(error.message,true);}
}
async function render(){
  cleanup();cleanup=()=>{};const current=++generation;
  const view=location.hash.slice(1) in views?location.hash.slice(1):'launch';
  document.querySelectorAll('nav a').forEach(a=>a.setAttribute('aria-current',a.dataset.view===view?'page':'false'));
  const root=document.querySelector('#workspace');root.replaceChildren();
  if(!selector.value){root.append(el('p',{class:'empty'},'No agent profiles.'));return;}
  localStorage.setItem('dm-agent',selector.value);status();
  const page=el('div',{class:'stack grow'});root.append(page);
  try{
    const dispose=await views[view](page,{agent:selector.value,boot,bus,current:()=>current===generation,refreshAgents});
    if(current===generation)cleanup=dispose??(()=>{});else dispose?.();
  }catch(error){if(current===generation){page.replaceChildren(el('div',{class:'error-list'},error.message));notice(error.message,true);}}
}
async function refreshAgents(selected){
  const rows=await api('/api/agents');const old=selected??selector.value??localStorage.getItem('dm-agent');
  selector.replaceChildren(...rows.map(row=>el('option',{value:row.name},row.name)));
  if(rows.some(row=>row.name===old))selector.value=old;
  boot.agents=rows.map(row=>row.name);await render();
}
selector.onchange=render;window.addEventListener('hashchange',render);
try{
  boot=await api('/api/bootstrap');setToken(boot.token);
  theme(['pink','dark','mono'].includes(localStorage.getItem('dm-theme'))?localStorage.getItem('dm-theme'):boot.theme);
  selector.append(...boot.agents.map(name=>el('option',{value:name},name)));
  if(boot.agents.includes(localStorage.getItem('dm-agent')))selector.value=localStorage.getItem('dm-agent');
  await render();
  const events=new EventSource('/api/events');
  events.addEventListener('update',event=>{const detail=JSON.parse(event.data);bus.dispatchEvent(new CustomEvent('update',{detail}));if(['runtime','status','resync'].includes(detail.topic))status();});
  events.onopen=()=>{document.querySelector('#connection').textContent='● connected';};
  events.onerror=()=>{document.querySelector('#connection').textContent='○ reconnecting';};
  notice('ready');
}catch(error){notice(error.message,true);document.querySelector('#workspace').append(el('pre',{class:'error-list'},error.message));}
