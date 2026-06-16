import { useState, useEffect, useCallback, useRef } from 'react'
import { marked } from 'marked'

/* ═══════════════════════════════════════════════
   TOKENS DE DESIGN
═══════════════════════════════════════════════ */
const T = {
  // Fonds
  bg:        '#111111',
  surface:   '#191919',
  surfaceUp: '#202020',
  card:      '#242424',
  cardHov:   '#2a2a2a',
  inputBg:   '#1e1e1e',

  // Bordures
  border:    '#2e2e2e',
  borderMd:  '#383838',
  borderLt:  '#444',

  // Textes
  text:      '#f0f0f0',
  textSub:   '#a0a0a0',
  textDim:   '#606060',
  textHint:  '#404040',

  // Accent Claude (amber)
  acc:       '#d97706',
  accHov:    '#f59e0b',
  accDim:    '#d9770618',
  accBorder: '#d9770630',
  accGlow:   '#d9770608',

  // Classes GPR
  cavity:    '#f43f5e',
  intact:    '#22c55e',
  utilities: '#818cf8',
}

const CLS_COLOR = { cavity: T.cavity, intact: T.intact, utilities: T.utilities }
const CLS_ICON  = { cavity: '⚠', intact: '✓', utilities: '⚙' }
const EXTS      = new Set(['jpg','jpeg','png','bmp'])

/* ═══════════════════════════════════════════════
   CSS GLOBAL
═══════════════════════════════════════════════ */
const GLOBAL_CSS = `
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: ${T.bg}; color: ${T.text};
    -webkit-font-smoothing: antialiased;
  }

  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: ${T.border}; border-radius: 99px; }
  ::-webkit-scrollbar-thumb:hover { background: ${T.borderMd}; }

  input, button { font-family: inherit; }
  button { cursor: pointer; }

  @keyframes spin    { to { transform: rotate(360deg); } }
  @keyframes fadeUp  { from { opacity:0; transform:translateY(12px) } to { opacity:1; transform:translateY(0) } }
  @keyframes shimmer { from { background-position:200% 0 } to { background-position:-200% 0 } }
  @keyframes dot     { 0%,80%,100%{ opacity:.2; transform:scale(.7) } 40%{ opacity:1; transform:scale(1) } }
  @keyframes pulse   { 0%,100%{ box-shadow:0 0 0 0 ${T.acc}30 } 50%{ box-shadow:0 0 0 6px transparent } }
  @keyframes gradIn  { from{opacity:0;transform:scaleX(.6)}to{opacity:1;transform:scaleX(1)} }
  @keyframes barGrow { from{width:0%} }

  /* Markdown */
  .md h1,.md h2,.md h3 { color:${T.acc}; margin:16px 0 6px; font-size:13px; font-weight:600; letter-spacing:.02em; }
  .md h1 { font-size:15px; }
  .md p  { margin:6px 0; line-height:1.75; }
  .md ul,.md ol { padding-left:18px; margin:6px 0; }
  .md li { margin:4px 0; line-height:1.7; }
  .md strong { color:${T.text}; font-weight:600; }
  .md em { color:${T.textSub}; }
  .md code { background:${T.surface}; border:1px solid ${T.border}; padding:1px 6px; border-radius:5px; font-size:11.5px; color:${T.acc}; }
  .md pre  { background:${T.surface}; border:1px solid ${T.border}; border-radius:8px; padding:12px; overflow:auto; margin:10px 0; }
  .md blockquote { border-left:3px solid ${T.acc}; padding:6px 12px; color:${T.textSub}; margin:8px 0; background:${T.accDim}; border-radius:0 6px 6px 0; }
  .md a { color:${T.acc}; text-decoration:none; }
  .md a:hover { text-decoration:underline; }
  .md hr { border:none; border-top:1px solid ${T.border}; margin:12px 0; }

  /* Drag-over */
  .drop-active { border-color:${T.acc} !important; background:${T.accDim} !important; }
`

/* ═══════════════════════════════════════════════
   ICÔNES
═══════════════════════════════════════════════ */
const Ico = {
  radar: (s=20) => (
    <svg width={s} height={s} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>
      <line x1="12" y1="3" x2="12" y2="7"/><line x1="12" y1="17" x2="12" y2="21"/>
      <line x1="3" y1="12" x2="7" y2="12"/><line x1="17" y1="12" x2="21" y2="12"/>
    </svg>
  ),
  send: (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
      <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
    </svg>
  ),
  search: (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
    </svg>
  ),
  upload: (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/>
      <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>
    </svg>
  ),
  file: (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="3" y="3" width="18" height="18" rx="2.5"/><circle cx="8.5" cy="8.5" r="1.5"/>
      <polyline points="21 15 16 10 5 21"/>
    </svg>
  ),
  chevron: (
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
      <polyline points="9 18 15 12 9 6"/>
    </svg>
  ),
}

/* ═══════════════════════════════════════════════
   SPINNER
═══════════════════════════════════════════════ */
const Spinner = ({ size=16, color=T.acc }) => (
  <span style={{
    width:size, height:size, border:`2px solid ${T.border}`,
    borderTopColor:color, borderRadius:'50%',
    animation:'spin .75s linear infinite', display:'inline-block', flexShrink:0,
  }}/>
)

/* ═══════════════════════════════════════════════
   BADGE CLASSE
═══════════════════════════════════════════════ */
const ClassBadge = ({ label, size='sm' }) => {
  const c = CLS_COLOR[label] || T.acc
  const p = size === 'lg' ? '5px 14px' : '2px 9px'
  const f = size === 'lg' ? 12 : 10
  return (
    <span style={{
      display:'inline-flex', alignItems:'center', gap:4,
      fontSize:f, fontWeight:600, padding:p, borderRadius:99,
      background:c+'18', color:c, border:`1px solid ${c}35`,
      letterSpacing:'.04em', lineHeight:1.4,
    }}>
      <span style={{fontSize:f+1}}>{CLS_ICON[label] || '•'}</span>
      {label}
    </span>
  )
}

/* ═══════════════════════════════════════════════
   HISTORIQUE — helpers localStorage
═══════════════════════════════════════════════ */
const STORAGE_KEY = 'gpr_history'

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]') } catch { return [] }
}
function saveHistory(list) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(list.slice(0, 100)))
}
function timeLabel(ts) {
  const now  = new Date()
  const date = new Date(ts)
  const diff = (now - date) / 1000
  if (diff < 60)   return 'À l\'instant'
  if (diff < 3600) return `${Math.floor(diff/60)} min`
  const today = now.toDateString()
  const yest  = new Date(now - 86400000).toDateString()
  if (date.toDateString() === today) return date.toLocaleTimeString('fr', { hour:'2-digit', minute:'2-digit' })
  if (date.toDateString() === yest)  return 'Hier'
  return date.toLocaleDateString('fr', { day:'numeric', month:'short' })
}
function groupByDate(convs) {
  const today = new Date().toDateString()
  const yest  = new Date(Date.now() - 86400000).toDateString()
  const groups = {}
  convs.forEach(c => {
    const d = new Date(c.ts).toDateString()
    const k = d === today ? 'Aujourd\'hui' : d === yest ? 'Hier' : new Date(c.ts).toLocaleDateString('fr', { day:'numeric', month:'long' })
    ;(groups[k] = groups[k] || []).push(c)
  })
  return groups
}

/* ═══════════════════════════════════════════════
   SIDEBAR
═══════════════════════════════════════════════ */
function Sidebar({ images, selected, onSelect, onFile, onNew, history, activeId, onHistoryClick, onHistoryDelete }) {
  const [tab,  setTab]  = useState('history') // 'history' | 'images'
  const [q,    setQ]    = useState('')
  const [over, setOver] = useState(false)
  const fileRef = useRef()

  const handleFile = f => {
    if (f && EXTS.has(f.name.split('.').pop().toLowerCase())) onFile(f)
  }

  const shown  = images.filter(x => x.label.toLowerCase().includes(q.toLowerCase()))
  const groups = groupByDate(history)

  const TabBtn = ({ id, label }) => (
    <button onClick={() => setTab(id)} style={{
      flex:1, padding:'6px 0', background:'transparent', border:'none',
      borderBottom: `2px solid ${tab===id ? T.acc : 'transparent'}`,
      color: tab===id ? T.text : T.textDim, fontSize:12, fontWeight: tab===id ? 600 : 400,
      cursor:'pointer', transition:'all .2s',
    }}>{label}</button>
  )

  return (
    <aside style={{
      width:272, background:T.surface, borderRight:`1px solid ${T.border}`,
      display:'flex', flexDirection:'column', height:'100vh',
      flexShrink:0, userSelect:'none',
    }}>

      {/* En-tête */}
      <div style={{
        padding:'14px 12px 10px',
        borderBottom:`1px solid ${T.border}`,
        background:`linear-gradient(180deg, ${T.surfaceUp} 0%, ${T.surface} 100%)`,
      }}>
        <div style={{ display:'flex', alignItems:'center', justifyContent:'space-between', marginBottom:10 }}>
          <div style={{ display:'flex', alignItems:'center', gap:9 }}>
            <div style={{
              width:32, height:32, borderRadius:9,
              background:`linear-gradient(135deg, ${T.acc}28, ${T.acc}08)`,
              border:`1px solid ${T.accBorder}`,
              display:'flex', alignItems:'center', justifyContent:'center', color:T.acc,
            }}>
              {Ico.radar(16)}
            </div>
            <div>
              <div style={{ fontSize:13, fontWeight:700, color:T.text }}>GPR B-scan</div>
              <div style={{ fontSize:10, color:T.textDim }}>Agent IA</div>
            </div>
          </div>
          {/* Bouton Nouvelle analyse */}
          <button onClick={onNew} title="Nouvelle analyse" style={{
            width:30, height:30, borderRadius:8, border:`1px solid ${T.border}`,
            background:T.card, color:T.textSub, cursor:'pointer',
            display:'flex', alignItems:'center', justifyContent:'center',
            fontSize:18, lineHeight:1, transition:'all .15s',
          }}
            onMouseEnter={e => { e.currentTarget.style.background=T.accDim; e.currentTarget.style.color=T.acc; e.currentTarget.style.borderColor=T.accBorder }}
            onMouseLeave={e => { e.currentTarget.style.background=T.card;    e.currentTarget.style.color=T.textSub; e.currentTarget.style.borderColor=T.border }}
          >+</button>
        </div>

        {/* Tabs */}
        <div style={{ display:'flex', borderBottom:`1px solid ${T.border}`, marginBottom:-10 }}>
          <TabBtn id="history" label="Historique"/>
          <TabBtn id="images"  label="Images"/>
        </div>
      </div>

      {/* ── TAB HISTORIQUE ── */}
      {tab === 'history' && (
        <div style={{ flex:1, overflowY:'auto', padding:'8px 6px' }}>
          {history.length === 0 ? (
            <div style={{ padding:'32px 12px', textAlign:'center', color:T.textDim, fontSize:12, lineHeight:1.7 }}>
              Aucune analyse.<br/>
              <span style={{ color:T.textHint }}>Sélectionnez une image et cliquez ▶</span>
            </div>
          ) : Object.entries(groups).map(([group, convs]) => (
            <div key={group}>
              <div style={{ fontSize:10, fontWeight:600, color:T.textHint, padding:'8px 8px 4px', textTransform:'uppercase', letterSpacing:'.06em' }}>
                {group}
              </div>
              {convs.map(conv => {
                const act = conv.id === activeId
                const cc  = CLS_COLOR[conv.cls] || T.acc
                return (
                  <div key={conv.id}
                    onClick={() => onHistoryClick(conv)}
                    style={{
                      padding:'8px 10px', borderRadius:9, cursor:'pointer', marginBottom:2,
                      background: act ? `linear-gradient(90deg,${T.acc}12,${T.acc}06)` : 'transparent',
                      border:`1px solid ${act ? T.accBorder : 'transparent'}`,
                      transition:'all .15s', position:'relative',
                    }}
                    onMouseEnter={e => {
                      if (!act) e.currentTarget.style.background=T.cardHov
                      e.currentTarget.querySelector('.del-btn').style.opacity='1'
                    }}
                    onMouseLeave={e => {
                      if (!act) e.currentTarget.style.background='transparent'
                      e.currentTarget.querySelector('.del-btn').style.opacity='0'
                    }}
                  >
                    <div style={{ display:'flex', alignItems:'center', justifyContent:'space-between', gap:6 }}>
                      <span style={{
                        fontSize:11.5, color: act ? T.text : T.textSub, fontWeight: act ? 500 : 400,
                        whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis', flex:1,
                      }}>{conv.title}</span>
                      <span style={{ fontSize:10, color:T.textHint, flexShrink:0 }}>{timeLabel(conv.ts)}</span>
                    </div>
                    <div style={{ display:'flex', alignItems:'center', gap:6, marginTop:4 }}>
                      <ClassBadge label={conv.cls}/>
                      <span style={{ fontSize:10, color:T.textDim }}>{(conv.conf*100).toFixed(0)}%</span>
                    </div>
                    {/* Bouton supprimer */}
                    <button className="del-btn"
                      onClick={e => { e.stopPropagation(); onHistoryDelete(conv.id) }}
                      style={{
                        position:'absolute', top:7, right:7, width:20, height:20,
                        borderRadius:5, border:'none', background:T.cavity+'22',
                        color:T.cavity, fontSize:11, cursor:'pointer', opacity:0,
                        display:'flex', alignItems:'center', justifyContent:'center',
                        transition:'opacity .15s',
                      }}
                    >✕</button>
                  </div>
                )
              })}
            </div>
          ))}
        </div>
      )}

      {/* ── TAB IMAGES ── */}
      {tab === 'images' && (
        <>
          <div style={{ padding:'8px 8px 4px' }}>
            <div style={{ position:'relative' }}>
              <span style={{ position:'absolute', left:9, top:'50%', transform:'translateY(-50%)', color:T.textDim, pointerEvents:'none' }}>
                {Ico.search}
              </span>
              <input value={q} onChange={e=>setQ(e.target.value)}
                placeholder="Rechercher…"
                style={{
                  width:'100%', padding:'6px 9px 6px 28px',
                  background:T.inputBg, border:`1px solid ${T.border}`,
                  borderRadius:8, color:T.text, fontSize:12, outline:'none',
                }}
                onFocus={e => e.target.style.borderColor=T.acc}
                onBlur={e  => e.target.style.borderColor=T.border}
              />
            </div>
          </div>
          <div style={{ flex:1, overflowY:'auto', padding:'2px 6px' }}>
            {shown.map((img, i) => {
              const cls = (img.label.match(/\[(.+?)\]/) || [])[1] || ''
              const name = img.label.split(']').slice(1).join(']').trim()
              const act  = selected?.path === img.path
              return (
                <div key={i} onClick={() => onSelect(img)} style={{
                  padding:'7px 10px', borderRadius:9, cursor:'pointer', marginBottom:2,
                  background: act ? `linear-gradient(90deg,${T.acc}12,${T.acc}06)` : 'transparent',
                  border:`1px solid ${act ? T.accBorder : 'transparent'}`,
                  transition:'all .15s',
                }}
                  onMouseEnter={e => { if (!act) e.currentTarget.style.background=T.cardHov }}
                  onMouseLeave={e => { if (!act) e.currentTarget.style.background='transparent' }}
                >
                  <div style={{ display:'flex', alignItems:'center', gap:7 }}>
                    <span style={{ color:T.textDim, flexShrink:0 }}>{Ico.file}</span>
                    <span style={{
                      fontSize:11.5, color: act ? T.text : T.textSub, fontWeight: act ? 500 : 400,
                      whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis',
                    }}>{name}</span>
                  </div>
                  {cls && <div style={{ marginTop:3, marginLeft:17 }}><ClassBadge label={cls}/></div>}
                </div>
              )
            })}
          </div>
        </>
      )}

      {/* Upload */}
      <div style={{ padding:'8px 8px 10px', borderTop:`1px solid ${T.border}` }}>
        <div
          className={over ? 'drop-active' : ''}
          onDragOver={e => { e.preventDefault(); setOver(true) }}
          onDragLeave={() => setOver(false)}
          onDrop={e => { e.preventDefault(); setOver(false); handleFile(e.dataTransfer.files[0]) }}
          onClick={() => fileRef.current.click()}
          style={{
            border:`1.5px dashed ${T.border}`, borderRadius:9,
            padding:'10px', textAlign:'center', cursor:'pointer',
            transition:'all .2s', color:T.textDim, fontSize:11.5,
            display:'flex', alignItems:'center', justifyContent:'center', gap:7,
          }}
          onMouseEnter={e => { e.currentTarget.style.borderColor=T.acc; e.currentTarget.style.color=T.acc }}
          onMouseLeave={e => { if (!over) { e.currentTarget.style.borderColor=T.border; e.currentTarget.style.color=T.textDim }}}
        >
          {Ico.upload} Uploader une image
        </div>
        <input ref={fileRef} type="file" accept=".jpg,.jpeg,.png,.bmp"
          style={{ display:'none' }} onChange={e=>handleFile(e.target.files[0])}/>
      </div>
    </aside>
  )
}

/* ═══════════════════════════════════════════════
   BARRE DE PROBA ANIMÉE
═══════════════════════════════════════════════ */
function ProbBar({ label, value }) {
  const c = CLS_COLOR[label] || T.acc
  return (
    <div>
      <div style={{ display:'flex', justifyContent:'space-between', fontSize:11, marginBottom:5, color:T.textSub }}>
        <span style={{ fontWeight:500, display:'flex', alignItems:'center', gap:5 }}>
          <span style={{ color:c }}>{CLS_ICON[label]||'•'}</span>{label}
        </span>
        <span style={{ fontWeight: value>.5 ? 700:400, color: value>.5 ? c : T.textDim }}>
          {(value*100).toFixed(1)}%
        </span>
      </div>
      <div style={{ height:6, borderRadius:99, background:T.border, overflow:'hidden' }}>
        <div style={{
          height:'100%', width:`${value*100}%`, borderRadius:99,
          background:`linear-gradient(90deg, ${c}bb, ${c})`,
          animation:'barGrow .9s cubic-bezier(.4,0,.2,1)',
          boxShadow: value>.5 ? `0 0 8px ${c}50` : 'none',
          transition:'box-shadow .3s',
        }}/>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════
   MESSAGE AI
═══════════════════════════════════════════════ */
function AIMessage({ data, image }) {
  const { prediction:p, interpretation, iterations, orig_img, gcam_img } = data
  const color   = CLS_COLOR[p.class_name] || T.acc
  const realCls = (image?.label.match(/\[(.+?)\]/) || [])[1] || '?'
  const name    = image?.label.split(']').slice(1).join(']').trim() || image?.label || ''
  const correct = realCls!=='?' && realCls.toLowerCase()===p.class_name.toLowerCase()

  return (
    <div style={{ animation:'fadeUp .4s ease', display:'flex', flexDirection:'column', gap:16 }}>

      {/* Bulle utilisateur */}
      <div style={{ display:'flex', justifyContent:'flex-end' }}>
        <div style={{
          maxWidth:'65%', background:T.card, border:`1px solid ${T.borderMd}`,
          borderRadius:'16px 16px 4px 16px', padding:'10px 14px',
        }}>
          <div style={{ display:'flex', alignItems:'center', gap:6, marginBottom:4 }}>
            <span style={{ color:T.textDim }}>{Ico.file}</span>
            <span style={{ fontSize:12.5, fontWeight:500, color:T.text }}>{name}</span>
          </div>
          {realCls!=='?' && (
            <div style={{ fontSize:11, color:T.textDim, display:'flex', alignItems:'center', gap:5 }}>
              Réelle : <ClassBadge label={realCls}/>
            </div>
          )}
        </div>
      </div>

      {/* Bulle AI */}
      <div style={{ display:'flex', gap:12 }}>
        {/* Avatar */}
        <div style={{
          width:34, height:34, borderRadius:10, flexShrink:0,
          background:`linear-gradient(135deg, ${T.acc}30, ${T.acc}10)`,
          border:`1px solid ${T.accBorder}`,
          display:'flex', alignItems:'center', justifyContent:'center', color:T.acc,
          boxShadow:`0 0 12px ${T.acc}15`, marginTop:2,
        }}>
          {Ico.radar(16)}
        </div>

        <div style={{ flex:1, display:'flex', flexDirection:'column', gap:10, minWidth:0 }}>

          {/* Card classification */}
          <div style={{
            background:T.card, border:`1px solid ${T.borderMd}`,
            borderRadius:'4px 14px 14px 14px', padding:18,
            boxShadow:`0 2px 12px ${T.bg}80`,
          }}>
            {/* Badge résultat */}
            <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:16, flexWrap:'wrap' }}>
              <div style={{
                display:'inline-flex', alignItems:'center', gap:8,
                padding:'7px 18px', borderRadius:99,
                background:`linear-gradient(135deg, ${color}20, ${color}08)`,
                border:`1px solid ${color}45`,
                boxShadow:`0 0 16px ${color}12`,
              }}>
                <span style={{ fontSize:17 }}>{CLS_ICON[p.class_name]||'?'}</span>
                <span style={{ fontSize:15, fontWeight:700, color }}>{p.class_name.toUpperCase()}</span>
                <span style={{ fontSize:12, color:T.textSub }}>{(p.confidence*100).toFixed(1)}%</span>
              </div>
              {realCls!=='?' && (
                <span style={{
                  fontSize:11, fontWeight:600, padding:'4px 10px', borderRadius:99,
                  color: correct ? T.intact : T.cavity,
                  background: (correct ? T.intact : T.cavity)+'18',
                  border:`1px solid ${(correct?T.intact:T.cavity)}30`,
                }}>
                  {correct ? '✓ Correct' : '✗ Incorrect'}
                </span>
              )}
            </div>

            {/* Probabilités */}
            <div style={{ display:'flex', flexDirection:'column', gap:9, marginBottom:16 }}>
              {Object.entries(p.all_probs).map(([k,v]) => <ProbBar key={k} label={k} value={v}/>)}
            </div>

            {/* Stats */}
            <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:8 }}>
              {[
                { v:`${(p.confidence*100).toFixed(1)}%`, l:'Confiance', c:color },
                { v:iterations,                           l:'Itérations agent', c:T.textDim },
              ].map(s => (
                <div key={s.l} style={{
                  background:T.bg, borderRadius:9, padding:'9px 12px',
                  border:`1px solid ${T.border}`,
                }}>
                  <div style={{ fontSize:19, fontWeight:700, color:s.c, lineHeight:1 }}>{s.v}</div>
                  <div style={{ fontSize:10, color:T.textDim, marginTop:4 }}>{s.l}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Visualisation */}
          {(orig_img || gcam_img) && (
            <div style={{
              background:T.card, border:`1px solid ${T.borderMd}`,
              borderRadius:14, padding:16,
              boxShadow:`0 2px 12px ${T.bg}80`,
            }}>
              <div style={{
                fontSize:10, fontWeight:600, color:T.textDim,
                textTransform:'uppercase', letterSpacing:'.08em', marginBottom:12,
              }}>
                Visualisation
              </div>
              <div style={{ display:'grid', gridTemplateColumns: orig_img&&gcam_img ? '1fr 1fr':'1fr', gap:10 }}>
                {orig_img && (
                  <div>
                    <img src={`data:image/jpeg;base64,${orig_img}`}
                      style={{ width:'100%', borderRadius:8, border:`1px solid ${T.border}`, display:'block' }} alt="original"/>
                    <div style={{ textAlign:'center', fontSize:10, color:T.textDim, marginTop:5, fontWeight:500 }}>Image originale</div>
                  </div>
                )}
                {gcam_img && (
                  <div>
                    <img src={`data:image/jpeg;base64,${gcam_img}`}
                      style={{ width:'100%', borderRadius:8, border:`1px solid ${T.border}`, display:'block' }} alt="grad-cam"/>
                    <div style={{ textAlign:'center', fontSize:10, color:T.textDim, marginTop:5, fontWeight:500 }}>
                      Grad-CAM <span style={{ color:T.cavity }}>·</span> zones d'attention
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Interprétation */}
          <div style={{
            background:T.card, border:`1px solid ${T.borderMd}`,
            borderRadius:14, padding:20,
            boxShadow:`0 2px 12px ${T.bg}80`,
          }}>
            <div style={{ display:'flex', alignItems:'center', gap:8, marginBottom:14 }}>
              <div style={{ fontSize:10, fontWeight:600, color:T.textDim, textTransform:'uppercase', letterSpacing:'.08em' }}>
                Interprétation
              </div>
              <div style={{ flex:1, height:1, background:`linear-gradient(90deg,${T.borderMd},transparent)` }}/>
              <span style={{ fontSize:10, color:T.textDim }}>Gemini Vision · RAG</span>
            </div>
            <div className="md" style={{ fontSize:13, color:T.text }}
              dangerouslySetInnerHTML={{ __html: marked.parse(interpretation||'') }}/>
          </div>

        </div>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════
   ÉTAT VIDE
═══════════════════════════════════════════════ */
function Welcome() {
  return (
    <div style={{
      flex:1, display:'flex', flexDirection:'column',
      alignItems:'center', justifyContent:'center',
      animation:'fadeUp .5s ease', padding:40, gap:18,
    }}>
      <div style={{
        width:72, height:72, borderRadius:18,
        background:`radial-gradient(circle at 30% 30%, ${T.acc}25, ${T.acc}06)`,
        border:`1.5px solid ${T.accBorder}`,
        display:'flex', alignItems:'center', justifyContent:'center',
        color:T.acc, boxShadow:`0 0 32px ${T.acc}12`,
        animation:'pulse 3s ease-in-out infinite',
      }}>
        {Ico.radar(32)}
      </div>
      <div>
        <div style={{ fontSize:22, fontWeight:700, color:T.text, textAlign:'center', marginBottom:8 }}>
          GPR B-scan Agent
        </div>
        <div style={{ fontSize:13, color:T.textSub, textAlign:'center', lineHeight:1.75, maxWidth:380 }}>
          Sélectionnez une image B-scan dans la liste ou glissez-en une pour démarrer l'analyse IA.
        </div>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════
   LOADER THINKING
═══════════════════════════════════════════════ */
function Thinking() {
  return (
    <div style={{ animation:'fadeUp .3s ease', display:'flex', gap:12 }}>
      <div style={{
        width:34, height:34, borderRadius:10, flexShrink:0,
        background:`linear-gradient(135deg, ${T.acc}30, ${T.acc}10)`,
        border:`1px solid ${T.accBorder}`,
        display:'flex', alignItems:'center', justifyContent:'center', color:T.acc,
      }}>
        {Ico.radar(16)}
      </div>
      <div style={{
        background:T.card, border:`1px solid ${T.borderMd}`,
        borderRadius:'4px 14px 14px 14px', padding:'14px 18px',
      }}>
        <div style={{ display:'flex', alignItems:'center', gap:9, marginBottom:7 }}>
          <Spinner size={13}/>
          <span style={{ fontSize:13, fontWeight:500, color:T.text }}>Analyse en cours…</span>
        </div>
        <div style={{ fontSize:11.5, color:T.textDim, lineHeight:1.7 }}>
          ResNet50 → Grad-CAM → Gemini Vision + RAG
        </div>
        <div style={{ display:'flex', gap:5, marginTop:12 }}>
          {[0,1,2].map(i => (
            <span key={i} style={{
              width:7, height:7, borderRadius:'50%',
              background:T.acc, display:'inline-block',
              animation:`dot 1.4s ease-in-out ${i*.2}s infinite`,
            }}/>
          ))}
        </div>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════
   APP
═══════════════════════════════════════════════ */
export default function App() {
  const [images,        setImages]       = useState([])
  const [sel,           setSel]          = useState(null)
  const [loading,       setLoading]      = useState(false)
  const [result,        setResult]       = useState(null)
  const [error,         setError]        = useState(null)
  const [inputVal,      setInputVal]     = useState('')
  const [history,       setHistory]      = useState(() => loadHistory())
  const [activeHistId,  setActiveHistId] = useState(null)
  const bottomRef = useRef()
  const inputRef  = useRef()

  useEffect(() => {
    fetch('/images').then(r=>r.json()).then(d => { setImages(d); if (d.length) setSel(d[0]) })
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior:'smooth' })
  }, [result, loading])

  const pushHistory = useCallback((imgLabel, imgPath, data) => {
    const cls  = data.prediction?.class_name  || '?'
    const conf = data.prediction?.confidence  || 0
    const name = imgLabel.split(']').slice(1).join(']').trim() || imgLabel
    const entry = {
      id:    Date.now().toString(),
      title: name,
      cls,
      conf,
      ts:    Date.now(),
      result: data,
      imgLabel,
      imgPath,
    }
    setHistory(prev => {
      const next = [entry, ...prev]
      saveHistory(next)
      return next
    })
    setActiveHistId(entry.id)
  }, [])

  const analyze = useCallback(async () => {
    if (loading) return
    const path = sel?.path
    if (!path) return
    setLoading(true); setResult(null); setError(null); setActiveHistId(null)
    try {
      const r = await fetch('/analyze', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({ path }),
      })
      if (!r.ok) throw new Error(`Erreur ${r.status}`)
      const data = await r.json()
      setResult(data)
      pushHistory(sel.label, sel.path, data)
    } catch(e) { setError(e.message) }
    setLoading(false)
  }, [sel, loading, pushHistory])

  const onFile = useCallback(async file => {
    setLoading(true); setResult(null); setError(null); setActiveHistId(null)
    const fd = new FormData(); fd.append('file', file)
    try {
      const r = await fetch('/upload_analyze', { method:'POST', body:fd })
      if (!r.ok) throw new Error(`Erreur ${r.status}`)
      const data = await r.json()
      const label = file.name
      setSel({ label, path: data.path })
      setResult(data)
      pushHistory(label, data.path, data)
    } catch(e) { setError(e.message) }
    setLoading(false)
  }, [pushHistory])

  const onHistoryClick = useCallback(conv => {
    setSel({ label: conv.imgLabel, path: conv.imgPath })
    setResult(conv.result)
    setError(null)
    setActiveHistId(conv.id)
  }, [])

  const onHistoryDelete = useCallback(id => {
    setHistory(prev => {
      const next = prev.filter(c => c.id !== id)
      saveHistory(next)
      return next
    })
    if (activeHistId === id) setActiveHistId(null)
  }, [activeHistId])

  const onNew = useCallback(() => {
    setResult(null); setError(null); setActiveHistId(null)
    setInputVal('')
    setTimeout(() => inputRef.current?.focus(), 50)
  }, [])

  const selName = sel?.label.split(']').slice(1).join(']').trim() || sel?.label || ''
  const selCls  = sel ? (sel.label.match(/\[(.+?)\]/) || [])[1] : null

  return (
    <>
      <style>{GLOBAL_CSS}</style>
      <div style={{ display:'flex', height:'100vh', overflow:'hidden', background:T.bg }}>

        <Sidebar
          images={images} selected={sel}
          onSelect={img=>{ setSel(img); setResult(null); setError(null); setActiveHistId(null) }}
          onFile={onFile}
          onNew={onNew}
          history={history}
          activeId={activeHistId}
          onHistoryClick={onHistoryClick}
          onHistoryDelete={onHistoryDelete}
          loading={loading}
        />

        {/* Zone principale */}
        <div style={{ flex:1, display:'flex', flexDirection:'column', overflow:'hidden', minWidth:0 }}>

          {/* Top bar */}
          <div style={{
            padding:'0 24px', height:52, borderBottom:`1px solid ${T.border}`,
            display:'flex', alignItems:'center', justifyContent:'space-between',
            background:T.surface, flexShrink:0,
          }}>
            <div style={{ display:'flex', alignItems:'center', gap:10, minWidth:0 }}>
              {selCls && <ClassBadge label={selCls} size="sm"/>}
              <span style={{
                fontSize:13, color: sel ? T.text : T.textDim,
                fontWeight: sel ? 500 : 400,
                whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis',
              }}>
                {sel ? selName : 'Aucune sélection'}
              </span>
            </div>
            <div style={{ display:'flex', alignItems:'center', gap:6, flexShrink:0 }}>
              <div style={{ width:7, height:7, borderRadius:'50%', background: loading ? T.acc : T.intact, transition:'background .3s', animation: loading ? 'pulse 1s infinite' : 'none' }}/>
              <span style={{ fontSize:11, color:T.textDim }}>{loading ? 'Analyse…' : 'Prêt'}</span>
            </div>
          </div>

          {/* Bande accent */}
          <div style={{
            height:2, flexShrink:0,
            background:`linear-gradient(90deg, ${T.acc}, ${T.utilities}60, transparent)`,
            animation:'gradIn .6s ease',
          }}/>

          {/* Scrollable */}
          <div style={{ flex:1, overflowY:'auto', padding:'28px 28px' }}>
            <div style={{ maxWidth:820, margin:'0 auto' }}>
              {!result && !loading && !error && <Welcome/>}
              {loading && <Thinking/>}
              {error && (
                <div style={{
                  background:T.cavity+'12', border:`1px solid ${T.cavity}35`,
                  borderRadius:12, padding:'12px 16px', fontSize:13, color:T.cavity,
                  display:'flex', alignItems:'center', gap:8,
                }}>
                  <span>⚠</span> {error}
                </div>
              )}
              {result && !loading && <AIMessage data={result} image={sel}/>}
            </div>
            <div ref={bottomRef}/>
          </div>

          {/* Input bar */}
          <div style={{
            padding:'10px 24px 18px', flexShrink:0,
            background:`linear-gradient(0deg, ${T.surface} 70%, transparent)`,
          }}>
            <div style={{ maxWidth:820, margin:'0 auto' }}>
              <div style={{
                background:T.inputBg, border:`1px solid ${T.borderMd}`,
                borderRadius:14, display:'flex', alignItems:'center',
                padding:'6px 6px 6px 14px', gap:8,
                boxShadow:`0 4px 24px ${T.bg}cc, 0 0 0 1px ${T.border}`,
                transition:'border-color .2s, box-shadow .2s',
              }}
                onFocus={() => inputRef.current?.focus()}
              >
                <input
                  ref={inputRef}
                  value={inputVal}
                  onChange={e => setInputVal(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); analyze() } }}
                  placeholder="Analyser une image, question sur GPR, cavité, utilities…"
                  disabled={loading}
                  style={{
                    flex:1, background:'transparent', border:'none', outline:'none',
                    fontSize:13, color: T.text, lineHeight:1.5,
                    padding:'6px 0', caretColor: T.acc,
                  }}
                />
                <button
                  onClick={analyze}
                  disabled={loading || !sel}
                  style={{
                    width:38, height:38, borderRadius:10, border:'none',
                    background: loading||!sel ? T.border : `linear-gradient(135deg, ${T.accHov}, ${T.acc})`,
                    color:'#fff', display:'flex', alignItems:'center', justifyContent:'center',
                    flexShrink:0, transition:'all .2s', opacity: loading||!sel ? .45 : 1,
                    boxShadow: loading||!sel ? 'none' : `0 2px 12px ${T.acc}40`,
                  }}
                  onMouseEnter={e => { if (!loading&&sel) e.currentTarget.style.transform='scale(1.06)' }}
                  onMouseLeave={e => { e.currentTarget.style.transform='scale(1)' }}
                >
                  {loading ? <Spinner size={15} color="#fff"/> : Ico.send}
                </button>
              </div>
            </div>
          </div>

        </div>
      </div>
    </>
  )
}
