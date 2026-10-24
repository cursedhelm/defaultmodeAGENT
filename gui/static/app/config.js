import {api,el,button,toolbar,heading,select,input,notice,pretty} from './ui.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/config`;
  const [schema,initial]=await Promise.all([api('/api/config/schema'),api(base)]);let data=initial,section='conversation',read=()=>({});const drafts=new Map();
  const navigation=el('div',{class:'panel config-sections'}),form=el('div',{class:'config-section'}),dirty=el('span',{class:'small muted'},'saved');
  function resolve(node){
    if(node.$ref)node=schema.$defs[node.$ref.split('/').pop()];
    if(node.anyOf){const nullable=node.anyOf.some(n=>n.type==='null');node={...resolve(node.anyOf.find(n=>n.type!=='null')??{}),nullable};}
    return node;
  }
  const get=(value,path)=>path.reduce((current,key)=>current?.[key],value);
  function editor(raw,value,path,readonly=false){
    const spec=resolve(raw);
    readonly=readonly||Boolean(raw.readOnly)||Boolean(spec.readOnly);
    if(spec.type==='object'&&spec.properties){
      const container=el('div',{}),getters={};
      for(const [key,child] of Object.entries(spec.properties)){
        const control=editor(child,value?.[key],path.concat(key),readonly);getters[key]=control.read;
        if(control.group){const group=el('details',{class:'config-subgroup'},el('summary',{},key),control.node);container.append(group);}
        else {const label=el('label',{title:child.description??'',for:control.id},key.replaceAll('_',' '));
          container.append(el('div',{class:'editor-row'+(get(data.overrides,path.concat(key))!==undefined?' is-override':'')},label,control.node));}
      }
      return {node:container,group:true,read:()=>Object.fromEntries(Object.entries(getters).map(([k,getValue])=>[k,getValue()]))};
    }
    const identifier='config-'+path.join('-');let control,readValue;
    if(spec.enum){control=select(spec.enum.map(v=>({id:String(v),label:String(v)})),String(value??spec.default??''));readValue=()=>spec.type==='integer'?Number(control.value):control.value;}
    else if(spec.type==='boolean'){control=el('input',{type:'checkbox',checked:Boolean(value)});readValue=()=>control.checked;}
    else if(['integer','number'].includes(spec.type)){control=input(value??'',{type:'number',step:spec.type==='integer'?1:'any',min:spec.minimum??spec.exclusiveMinimum,max:spec.maximum});readValue=()=>{
      if(control.value===''&&!spec.nullable)throw new Error(path.join('.')+' requires a number');const result=Number(control.value);if(!Number.isFinite(result))throw new Error('Invalid number');return result;};}
    else if(spec.type==='array'||spec.type==='object'){control=el('textarea',{spellcheck:false,'aria-label':path.join('.')},pretty(value??(spec.type==='array'?[]:{})));readValue=()=>JSON.parse(control.value);}
    else{control=input(value??'');readValue=()=>control.value;}
    control.id=identifier;control.addEventListener('input',()=>dirty.textContent='● unsaved');
    if(spec.nullable){const inherit=el('input',{type:'checkbox',checked:value===null||value===undefined});control.disabled=inherit.checked;
      inherit.disabled=readonly;control.disabled=readonly||inherit.checked;
      inherit.onchange=()=>{control.disabled=readonly||inherit.checked;dirty.textContent='● unsaved';};
      return {id:identifier,node:el('div',{class:'stack'},el('label',{class:'nullable'},inherit,'null / inherit'),control),read:()=>inherit.checked?null:readValue()};}
    control.disabled=readonly;return {id:identifier,node:control,read:readValue};
  }
  function draw(){
    navigation.replaceChildren(...Object.keys(schema.properties).map(key=>button(key.replaceAll('_',' '),()=>{drafts.set(section,read());section=key;draw();},'list-button'+(key===section?' active':''))));
    const control=editor(schema.properties[section],drafts.get(section)??data.effective[section],[section]);read=control.read;form.replaceChildren(control.node);dirty.textContent=section==='web'?'Application defaults · bot_config.py':JSON.stringify(read())===JSON.stringify(data.effective[section])?'saved':'● unsaved';
    root.querySelectorAll('button').forEach(node=>{if(['Save','Reset section'].includes(node.textContent))node.disabled=section==='web';});
  }
  function diff(before,after){
    if(after&&typeof after==='object'&&!Array.isArray(after)){const result={};for(const key of Object.keys(after)){const value=diff(before?.[key],after[key]);if(value!==undefined)result[key]=value;}return Object.keys(result).length?result:undefined;}
    return JSON.stringify(before)===JSON.stringify(after)?undefined:after;
  }
  root.append(heading('Config',dirty),toolbar(button('Save',async()=>{const patch=diff(data.effective[section],read());if(patch===undefined){notice('No changes');return;}
    data=await api(base,{method:'PATCH',body:{revision:data.revision,patch:{[section]:patch}}});drafts.delete(section);draw();notice('Saved · applies on next launch / reconnect');},'primary'),
    button('Reset section',async()=>{data=await api(base,{method:'PATCH',body:{revision:data.revision,reset:[section]}});drafts.delete(section);draw();notice('Section overrides reset');}),
    button('Reload',async()=>{data=await api(base);drafts.clear();draw();}),el('span',{class:'small muted'},'● override · saved settings')),
    el('div',{class:'split split-wide'},navigation,el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'Settings')),form)));
  draw();
}
