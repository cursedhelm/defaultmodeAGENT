import {api,el,button,panel,toolbar,heading,select,notice,observe,query,progressBar} from './ui.js';

const STATUS_MARK={completed:'✓',reading:'●',unread:'○'};
const INGEST_LABEL={pending:'queued for conversion',processing:'converting',failed:'failed'};

const duration=seconds=>{seconds=Math.max(0,Math.round(seconds));const d=Math.floor(seconds/86400),h=Math.floor(seconds%86400/3600),m=Math.floor(seconds%3600/60);
  return d?`${d}d ${h}h`:h?`${h}h ${m}m`:m?`${m}m`:`${seconds}s`;};
const since=iso=>{const t=Date.parse(iso);return Number.isNaN(t)?'':`${duration((Date.now()-t)/1000)} ago`;};
// Server-rendered Markdown (raw HTML disabled, see tools/bookshelf/view.render_html).
const rich=(tag,cls,html)=>{const node=el(tag,{class:cls});node.innerHTML=html??'';return node;};
const byline=book=>[book.title,book.author].filter(Boolean).join(' · ');

export async function mount(root,ctx){
  const base=`/api/agents/${encodeURIComponent(ctx.agent)}/bookshelf`;
  const media=(book,path)=>`${base}/books/${book}/media/${path.split('/').map(encodeURIComponent).join('/')}`;
  let overview=null,reader=null,bookId=null,ordinal=null,outline=[],mode='read',request=0;

  const readerPick=el('span',{});
  root.append(heading('Bookshelf',el('span',{class:'small muted'},ctx.agent,readerPick)));
  const nowBox=el('div',{class:'now-reading'});
  const shelfList=el('div',{class:'row-list'}),inboxNote=el('p',{class:'small muted'});
  const readTab=el('button',{type:'button','aria-pressed':'true',onclick:()=>setMode('read')},'Read');
  const journalTab=el('button',{type:'button','aria-pressed':'false',onclick:()=>setMode('journal')},'Journal');
  const readerTitle=el('h2',{},'Reader');
  const sectionPick=el('select',{'aria-label':'Section',onchange:()=>open(bookId,Number(sectionPick.value))});
  const prev=button('◀ Prev',()=>ordinal>0&&open(bookId,ordinal-1));
  const next=button('Next ▶',()=>open(bookId,ordinal+1));
  const toCursor=button('Agent cursor',()=>{const book=shelfBook(bookId);if(book)open(bookId,Math.min(book.next_ordinal,book.chunk_count-1));});
  const position=el('span',{class:'small muted'});
  const scrubber=el('div',{class:'scrubber',role:'group','aria-label':'Sections: filled are read, dark have reflections, outlined is the agent cursor'});
  const banner=el('p',{class:'small reader-banner'});
  const text=el('article',{class:'book-text',tabIndex:0});
  const margin=el('aside',{class:'reader-margin'});
  const readView=el('div',{class:'stack'},toolbar(prev,sectionPick,next,toCursor,position),scrubber,banner,el('div',{class:'reader-body'},text,margin));
  const journalView=el('div',{class:'row-list hidden'});
  const readerPanel=el('section',{class:'panel'},el('div',{class:'panel-title'},readerTitle,el('div',{class:'toolbar tabs'},readTab,journalTab)),
    el('div',{class:'panel-body'},readView,journalView));
  const layout=el('div',{class:'shelf-layout'},panel('Shelf',shelfList,inboxNote),readerPanel);
  root.append(nowBox,layout);

  const shelfBook=id=>overview?.books.find(book=>book.id===id);
  const q=extra=>'?'+query({reader,...extra});

  function setMode(value){mode=value;readTab.setAttribute('aria-pressed',String(mode==='read'));journalTab.setAttribute('aria-pressed',String(mode==='journal'));
    readView.classList.toggle('hidden',mode!=='read');journalView.classList.toggle('hidden',mode!=='journal');
    if(mode==='journal')loadJournal().catch(e=>notice(e.message,true));}

  function drawNow(){
    const o=overview,current=o.current,last=o.last_read;
    if(!current&&!last){nowBox.replaceChildren(panel('Now reading',el('p',{class:'muted'},
      o.books.some(b=>b.status==='ready')?'Not reading anything yet. The READER picks a book from its curiosity on its next tick.':'No ready books yet.')));return;}
    const body=[];
    if(current){
      const cover=current.cover?el('img',{src:media(current.id,current.cover),alt:'',class:'cover'}):el('div',{class:'cover cover-blank'},current.format.toUpperCase());
      const facts=[o.next_locator&&`next: ${o.next_locator}`,o.pace_seconds&&`~${duration(o.pace_seconds)} per section`,o.eta_seconds&&`~${duration(o.eta_seconds)} to finish`].filter(Boolean).join(' · ');
      body.push(el('div',{class:'now-head'},cover,el('div',{class:'stack grow'},el('div',{class:'node-title'},byline(current)),
        progressBar(current.percent/100,`section ${current.next_ordinal} of ${current.chunk_count} read`,`${current.percent.toFixed(1)}%`),
        el('span',{class:'small muted'},facts),toolbar(button('Open at cursor',()=>open(current.id,Math.min(current.next_ordinal,current.chunk_count-1)),'primary')))));
    }else body.push(el('p',{class:'small muted'},'Between books. The READER will choose the next one on its next tick.'));
    if(last){
      body.push(el('div',{class:'last-read'},
        el('div',{class:'row-meta'},el('span',{},`Last read · ${last.title} · ${last.locator} · section ${last.ordinal+1}/${last.chunk_count}`),el('span',{},`${last.read_at} · ${since(last.created_at)}`)),
        rich('blockquote','excerpt',last.excerpt_html),
        rich('div','reflection prose',last.reflection_html),
        toolbar(button('Open this section',()=>open(last.book_id,last.ordinal)))));
    }
    nowBox.replaceChildren(panel('Now reading',...body));
  }

  function drawShelf(){
    shelfList.replaceChildren(...overview.books.map(book=>{
      const state=book.status==='ready'?`${STATUS_MARK[book.reader_status]??''} ${book.reader_status}${book.reader_status==='reading'?` · ${book.percent.toFixed(0)}%`:''}`:INGEST_LABEL[book.status];
      const extra=[book.format.toUpperCase(),`${book.chunk_count} sections`,book.reflections?`${book.reflections} reflections`:null,
        book.embedding_status&&book.embedding_status!=='ready'?`vectors ${book.embedding_status}`:null].filter(Boolean).join(' · ');
      return el('div',{class:'item-row',tabIndex:0,'aria-selected':String(book.id===bookId),
          onclick:()=>book.status==='ready'&&pick(book),onkeydown:e=>{if(e.key==='Enter'&&book.status==='ready')pick(book);}},
        el('div',{class:'row-meta'},el('span',{},book.current?'now reading':''),el('span',{},state)),
        el('div',{},byline(book)),el('div',{class:'small muted'},extra),
        book.error?el('div',{class:'small error-text'},book.error):null);
    }));
    if(!overview.books.length)shelfList.append(el('p',{class:'empty'},'The shelf is empty.'));
    inboxNote.textContent=overview.inbox.length?`${overview.inbox.length} file(s) waiting: ${overview.inbox.join(', ')} · registered on the agent's next launch`
      :`Drop PDF or EPUB files into cache/${ctx.agent}/bookshelf/inbox; they are added on the agent's next launch.`;
  }

  async function pick(book){
    if(book.id===bookId)return;
    await open(book.id,book.reader_status==='completed'||!book.next_ordinal?0:Math.min(book.next_ordinal,book.chunk_count-1));
  }

  async function loadOutline(){
    const result=await api(`${base}/books/${bookId}/outline${q()}`);outline=result.sections;
    sectionPick.replaceChildren(...outline.map(s=>el('option',{value:s.ordinal},`${s.ordinal+1}. ${s.locator}${s.heading&&!s.locator.includes(s.heading)?` — ${s.heading}`:''}`)));
    scrubber.replaceChildren(...outline.map(s=>el('span',{class:[s.read?'read':'',s.reflected?'reflected':''].join(' ').trim()||undefined,
      title:`${s.ordinal+1}. ${s.locator}${s.reflected?' · reflected':s.read?' · read':''}`,onclick:()=>open(bookId,s.ordinal)})));
  }

  function markScrubber(cursor){
    [...scrubber.children].forEach((node,i)=>{node.classList.toggle('here',i===ordinal);node.classList.toggle('cursor',i===cursor);});
  }

  async function open(id,target){
    const seq=++request;
    if(id!==bookId){bookId=id;await loadOutline();if(seq!==request||!ctx.current())return;drawShelf();if(mode==='journal')loadJournal();}
    if(target==null||target<0)return;
    const chunk=await api(`${base}/books/${id}/chunks/${target}${q()}`);
    if(seq!==request||!ctx.current())return;
    ordinal=chunk.ordinal;sectionPick.value=String(ordinal);
    readerTitle.textContent=byline(chunk);
    position.textContent=`section ${ordinal+1} of ${chunk.chunk_count} · ${chunk.locator}`;
    prev.disabled=chunk.prev===null;next.disabled=chunk.next===null;
    banner.textContent=chunk.is_cursor?'The agent reads this section next.':chunk.read?'':'Not yet reached by the agent.';
    banner.classList.toggle('hidden',!banner.textContent);
    text.innerHTML=chunk.html;text.scrollTop=0;
    const r=chunk.reflection;
    margin.replaceChildren(el('h3',{},'Reflection'),
      r?el('div',{class:'stack'},el('span',{class:'small muted'},`${r.read_at} · ${since(r.created_at)}`),rich('div','reflection prose',r.html))
       :el('p',{class:'small muted'},chunk.read?'No reflection was stored for this section.':'The agent has not reflected on this section yet.'));
    markScrubber(chunk.cursor);
  }

  async function loadJournal(){
    const result=await api(`${base}/journal${q({book:bookId,limit:200})}`);if(!ctx.current())return;
    journalView.replaceChildren(...result.entries.map(entry=>el('div',{class:'item-row',tabIndex:0,
        onclick:()=>{setMode('read');open(entry.book_id,entry.ordinal);},onkeydown:e=>{if(e.key==='Enter'){setMode('read');open(entry.book_id,entry.ordinal);}}},
      el('div',{class:'row-meta'},el('span',{},`${entry.locator} · section ${entry.ordinal+1}/${entry.chunk_count}`),el('span',{},entry.read_at)),
      rich('div','reflection prose',entry.html))));
    if(!result.entries.length)journalView.append(el('p',{class:'empty'},'No reflections yet.'));
  }

  async function refresh(){
    const result=await api(base+q());if(!ctx.current())return;overview=result;
    if(!overview.available){
      nowBox.replaceChildren(panel('Now reading',el('p',{class:'muted'},`No bookshelf yet. Drop PDF or EPUB files into cache/${ctx.agent}/bookshelf/inbox and launch the agent.`)));
      layout.classList.add('hidden');return;}
    layout.classList.remove('hidden');reader=overview.reader;
    readerPick.replaceChildren(...(overview.readers.length>1?[' · reader ',select(overview.readers,reader,value=>{reader=value;bookId=null;refresh().catch(e=>notice(e.message,true));})]:[]));
    drawNow();drawShelf();
    if(!bookId){const first=overview.current??overview.books.find(b=>b.status==='ready');
      if(first)await open(first.id,Math.min(first.next_ordinal,first.chunk_count-1));
      else{text.replaceChildren(el('p',{class:'muted'},'Nothing to read yet.'));margin.replaceChildren();}}
    else{await loadOutline();if(ordinal!==null)await open(bookId,ordinal);if(mode==='journal')await loadJournal();}
  }

  const keys=event=>{
    if(mode!=='read'||event.altKey||event.ctrlKey||event.metaKey||/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName))return;
    if(event.key==='ArrowLeft'&&!prev.disabled){event.preventDefault();prev.click();}
    else if(event.key==='ArrowRight'&&!next.disabled){event.preventDefault();next.click();}
  };
  document.addEventListener('keydown',keys);
  await refresh();
  const stop=observe(ctx,event=>{const d=event.detail;
    // Events name the cache folder, whose case can differ from the profile name.
    if((d.topic==='bookshelf'&&d.agent?.toLowerCase()===ctx.agent.toLowerCase())||d.topic==='resync')refresh().catch(e=>notice(e.message,true));});
  return()=>{stop();document.removeEventListener('keydown',keys);};
}
