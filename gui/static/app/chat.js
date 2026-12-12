import {api,operation,el,button,toolbar,heading,select,input,field,notice,observe,query,id} from './ui.js';

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}`;let roomId='',actorId='',replyId=null,attachments=[],rows=[],loading=false,follow=true;
  const roomsData=await api('/api/rooms');let participants=roomsData.participants;
  if(!participants.length)participants=[await api('/api/personas',{method:'POST',body:{id:'tui:user:local',name:'operator'}})];
  actorId=participants.some(p=>p.id===sessionStorage.getItem('dm-actor'))?sessionStorage.getItem('dm-actor'):participants[0].id;
  roomId=roomsData.rooms.some(r=>r.id===sessionStorage.getItem('dm-room'))?sessionStorage.getItem('dm-room'):roomsData.rooms[0]?.id;
  const rooms=el('div',{class:'panel row-list chat-rooms'}),transcript=el('div',{class:'chat-transcript'}),members=el('div',{class:'panel-body'}),commands=el('div',{class:'private-results hidden'});
  const composer=el('textarea',{class:'composer',placeholder:'Message','aria-label':'Message',rows:3}),replyStrip=el('div',{class:'reply-strip'}),files=el('div',{class:'toolbar'});
  const actor=select(participants.map(p=>({id:p.id,label:p.name})),actorId,async value=>{actorId=value;sessionStorage.setItem('dm-actor',value);await joinActor();await load();});
  const newId=input('',{placeholder:'User ID','aria-label':'User ID'}),newName=input('',{placeholder:'Display name','aria-label':'Display name'});
  const roomName=input('',{placeholder:'Room name','aria-label':'Room name'}),roomKind=select([{id:'group',label:'Group'},{id:'dm',label:'DM'}],'group');
  const providers=await api('/api/providers?'+query({agent:ctx.agent}));
  const provider=select([{id:'',label:'Provider'},...providers.map(p=>({id:p.id,label:p.id}))]),model=input('',{placeholder:'Model','aria-label':'Chat model'}),catalogue=el('datalist',{id:'chat-models-'+id()});model.setAttribute('list',catalogue.id);
  let catalogSequence=0;provider.onchange=async()=>{const sequence=++catalogSequence;if(!provider.value)return;model.value=providers.find(p=>p.id===provider.value)?.default_model??'';
    try{const data=await api(base+'/models?'+query({provider:provider.value}));if(sequence===catalogSequence)catalogue.replaceChildren(...data.models.map(value=>el('option',{value})));}catch(error){notice(error.message,true);}};
  const file=el('input',{type:'file',multiple:true,class:'hidden','aria-label':'Attach files'});
  const status=el('span',{class:'small muted'}),newMessages=button('Latest',async()=>{follow=true;await load();});
  const commandPicker=select([{id:'',label:'Command'},...ctx.boot.commands.map(value=>({id:value,label:'/'+value}))]);commandPicker.onchange=()=>{composer.value='/'+commandPicker.value+' ';composer.focus();commandPicker.value='';};
  const intensity=input('70',{type:'number',min:0,max:100,'aria-label':'Persona intensity'});
  const thinking=select(['default','none','minimal','low','medium','high','max'].map(v=>({id:v,label:'think '+v})),'default');thinking.setAttribute('aria-label','Thinking level');
  const thinkTokens=input('',{type:'number',min:1,placeholder:'tokens','aria-label':'Thinking token budget'});
  root.append(heading('Chat',ctx.agent),toolbar(actor,button('Older',older),newMessages,button('Stop room',()=>api(`/api/rooms/${encodeURIComponent(roomId)}/stop`,{method:'POST'})),status));
  const left=el('aside',{class:'chat-column'},rooms,field('New room',roomName),roomKind,button('Create room',async()=>{const room=await api('/api/rooms',{method:'POST',body:{name:roomName.value,kind:roomKind.value}});roomId=room.id;rows=[];await joinActor();await refreshRooms();await load();}),
    el('details',{},el('summary',{},'Persona'),el('div',{class:'stack'},newId,newName,button('Use persona',async()=>{const person=await api('/api/personas',{method:'POST',body:{id:newId.value,name:newName.value}});
      actorId=person.id;const all=await api('/api/rooms');participants=all.participants;actor.replaceChildren(...participants.map(p=>el('option',{value:p.id},p.name)));actor.value=actorId;await joinActor();await load();})),
      button('Historical users',loadPersonas),button('Resolve names',async()=>{await operation(await api(base+'/personas/resolve',{method:'POST'}));await loadPersonas();})));
  const middle=el('section',{class:'chat-column'},transcript,commands,replyStrip,files,composer,
    toolbar(file,button('Attach',()=>file.click()),commandPicker,el('span',{class:'spacer'}),button('Send',send,'primary')));
  const right=el('aside',{class:'chat-column chat-members'},el('div',{class:'stack'},field('Connect agent',provider),model,catalogue,
    button('Add agent',async()=>{if(!provider.value)throw new Error('Select a provider');await operation(await api(base+'/connect',{method:'POST',body:{room_id:roomId,provider:provider.value,model:model.value||null}}));await load();},'primary')),
    el('section',{class:'panel'},el('div',{class:'panel-title'},el('h2',{},'Members')),members));
  root.append(el('div',{class:'chat-layout'},left,middle,right));
  async function joinActor(){if(roomId&&actorId)await api(`/api/rooms/${encodeURIComponent(roomId)}/members`,{method:'POST',body:{participant_id:actorId}});}
  async function refreshRooms(){const data=await api('/api/rooms');if(!ctx.current())return;
    rooms.replaceChildren(...data.rooms.map(room=>button((room.kind==='dm'?'◇ ':'# ')+room.name,async()=>{roomId=room.id;sessionStorage.setItem('dm-room',roomId);rows=[];replyId=null;follow=true;await joinActor();await refreshRooms();await load();},'list-button'+(room.id===roomId?' active':''))));}
  function renderMessages(){
    transcript.replaceChildren(...rows.map(row=>el('article',{class:'message '+row.kind},
      el('div',{class:'message-head'},el('strong',{},row.author_name),el('time',{},new Date(row.created_at).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})),el('span',{class:'muted'},'#'+row.id.slice(0,8)),
        row.kind==='utterance'?button('Reply',()=>{replyId=row.id;replyStrip.replaceChildren(`↳ ${row.author_name} · #${row.id.slice(0,8)}`,button('×',()=>{replyId=null;replyStrip.replaceChildren();}));composer.focus();}):null),
      row.reply_id?el('div',{class:'small muted'},'↳ #'+row.reply_id.slice(0,8)):null,el('div',{class:'message-body'},row.content),
      row.attachments?.length?el('div',{class:'attachments'},row.attachments.map(a=>el('a',{href:'/api/attachments/'+a.id,download:a.filename},a.filename+' '))):null)));
    if(!rows.length)transcript.append(el('div',{class:'empty'},'No messages.'));if(follow)transcript.scrollTop=transcript.scrollHeight;
  }
  function renderMembers(data){
    members.replaceChildren(...data.members.map(member=>{const state=data.runtimes[member.id];return el('div',{class:'member'},el('strong',{},'@'+member.handle),
      el('div',{class:'small muted'},state?[state.state,state.queue?.queued_inference?state.queue.queued_inference+' queued':null].filter(Boolean).join(' · '):member.kind),
      member.kind==='agent'?toolbar(button('Remove',async()=>{await api(`/api/rooms/${encodeURIComponent(roomId)}/members/${encodeURIComponent(member.id)}`,{method:'DELETE'});await load();}),
        button('Disconnect',async()=>{await operation(await api(`/api/agents/${encodeURIComponent(member.profile)}/disconnect`,{method:'POST'}));await load();})):null,
      state?toolbar(button(state.dmn?'DMN stop':'DMN start',()=>command(member.handle,'dmn '+(state.dmn?'stop':'start'))),button(state.reader?'Reader stop':'Reader start',()=>command(member.handle,'reader '+(state.reader?'stop':'start')))):null,
      state?toolbar(button(state.processing?'Pause':'Resume',()=>command(member.handle,state.processing?'kill':'resume')),button('Attention',()=>command(member.handle,'attention status'))):null,
      state&&member.profile===ctx.agent?toolbar(intensity,button('Set',()=>command(member.handle,'persona '+intensity.value))):null,
      state&&member.profile===ctx.agent?toolbar(thinking,thinkTokens,button('Think',()=>command(member.handle,'think '+(thinkTokens.value.trim()||thinking.value)))):null); }));
    const active=Object.values(data.runtimes);status.textContent=active.length?active.map(state=>`${state.state}${state.queue?.queued_inference?' · '+state.queue.queued_inference+' queued':''}`).join(' / '):'No connected agents';
    commands.replaceChildren(...[...data.commands].reverse().map(result=>el('div',{class:'line'},el('div',{class:'small muted'},result.command),el('pre',{},result.content))));commands.classList.toggle('hidden',!data.commands.length);
  }
  async function load(){if(loading||!roomId||!ctx.current())return;loading=true;const selectedRoom=roomId;
    try{const data=await api(`/api/rooms/${encodeURIComponent(roomId)}/messages?`+query({actor:actorId}));if(!ctx.current()||selectedRoom!==roomId)return;
      const byId=new Map(rows.map(row=>[row.id,row]));data.messages.forEach(row=>byId.set(row.id,row));rows=[...byId.values()].sort((a,b)=>a.seq-b.seq);renderMessages();renderMembers(data);
    }finally{loading=false;}}
  async function older(){if(!rows.length)return;const data=await api(`/api/rooms/${encodeURIComponent(roomId)}/messages?`+query({actor:actorId,before:Math.min(...rows.map(row=>row.seq))}));follow=false;rows=[...data.messages,...rows].filter((r,i,a)=>a.findIndex(other=>other.id===r.id)===i);renderMessages();}
  async function command(handle,text){await joinActor();await operation(await api(`/api/rooms/${encodeURIComponent(roomId)}/messages`,{method:'POST',body:{request_id:id(),actor_id:actorId,text:`/agent ${handle} ${text}`}}));await load();}
  let sending=false;
  async function send(){if(sending)return;if(!composer.value.trim()&&!attachments.length)return;sending=true;
    try{await joinActor();const text=composer.value;const receipt=await api(`/api/rooms/${encodeURIComponent(roomId)}/messages`,{method:'POST',body:{request_id:id(),actor_id:actorId,text,reply_id:replyId,attachments:attachments.map(a=>a.id)}});
      composer.value='';attachments=[];files.replaceChildren();replyId=null;replyStrip.replaceChildren();follow=true;
      await operation(receipt);await load();
    }finally{sending=false;}}
  composer.onkeydown=event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();send().catch(error=>notice(error.message,true));}};
  transcript.onscroll=()=>{follow=transcript.scrollHeight-transcript.scrollTop-transcript.clientHeight<40;};
  file.onchange=async()=>{file.disabled=true;try{for(const blob of file.files){if(blob.size>ctx.boot.attachment_bytes)throw new Error('Attachment exceeds configured limit');
    const result=await api('/api/attachments?'+query({filename:blob.name}),{method:'POST',body:blob,headers:{'Content-Type':blob.type||'application/octet-stream'}});attachments.push(result);
    const chip=el('span',{class:'file-chip'},blob.name,button('×',()=>{attachments=attachments.filter(a=>a.id!==result.id);chip.remove();}));files.append(chip);}
  }catch(error){notice(error.message,true);}finally{file.value='';file.disabled=false;}};
  async function loadPersonas(){const historical=await api(base+'/personas');const picker=select([{id:'',label:'Choose historical user'},...historical.map(p=>({id:p.id,label:p.name}))]);picker.onchange=()=>{newId.value=picker.value;newName.value=historical.find(p=>p.id===picker.value)?.name??picker.value;};newName.parentElement.append(picker);}
  await joinActor();await refreshRooms();await load();
  const off=observe(ctx,event=>{if(['chat','status','resync','operation'].includes(event.detail.topic)){load().catch(error=>notice(error.message,true));if(event.detail.topic==='chat')refreshRooms().catch(error=>notice(error.message,true));}});
  return off;
}
