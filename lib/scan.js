/* Motor de escaneo: detección de documento, perspectiva y mejora "Magic Color".
   Usa OpenCV (cv). Funciona igual en el navegador y en Node (para las pruebas). */
(function(root){
'use strict';
const clamp=(v,a,b)=>v<a?a:v>b?b:v;
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);

function orderQuad(p){
  const s=p.map(q=>q.x+q.y),d=p.map(q=>q.x-q.y);
  const tl=p[s.indexOf(Math.min(...s))],br=p[s.indexOf(Math.max(...s))],tr=p[d.indexOf(Math.max(...d))],bl=p[d.indexOf(Math.min(...d))];
  return [tl,tr,br,bl];
}
function quadArea(q){let a=0;for(let i=0;i<4;i++){const p=q[i],n=q[(i+1)%4];a+=p.x*n.y-n.x*p.y}return Math.abs(a)/2}
function angleOk(q){ // ángulos interiores razonables (perspectiva moderada)
  for(let i=0;i<4;i++){
    const a=q[(i+3)%4],b=q[i],c=q[(i+1)%4];
    const v1={x:a.x-b.x,y:a.y-b.y},v2={x:c.x-b.x,y:c.y-b.y};
    const cos=(v1.x*v2.x+v1.y*v2.y)/(Math.hypot(v1.x,v1.y)*Math.hypot(v2.x,v2.y)+1e-9);
    const ang=Math.acos(clamp(cos,-1,1))*180/Math.PI;
    if(ang<50||ang>130)return false;
  }
  return true;
}
function isConvex(q){let sg=0;for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],c=q[(i+2)%4];const z=(b.x-a.x)*(c.y-b.y)-(b.y-a.y)*(c.x-b.x);if(z===0)continue;const s=z>0?1:-1;if(sg&&s!==sg)return false;sg=s}return true}

/* contorno -> cuadrilátero */
function contourToQuad(cv,cnt){
  const hull=new cv.Mat();cv.convexHull(cnt,hull,false,true);
  const peri=cv.arcLength(hull,true);let quad=null;
  const ap=new cv.Mat();
  for(let e=.012;e<=.1;e+=.006){
    cv.approxPolyDP(hull,ap,e*peri,true);
    if(ap.rows===4){quad=[];for(let i=0;i<4;i++)quad.push({x:ap.data32S[i*2],y:ap.data32S[i*2+1]});break}
  }
  if(!quad){
    const rr=cv.minAreaRect(hull),pts=cv.RotatedRect.points(rr);
    quad=pts.map(p=>({x:p.x,y:p.y}));
  }
  ap.delete();hull.delete();
  return orderQuad(quad);
}

/* respaldo de bordes a lo largo de cada lado (mapa de gradiente 8U) */
function edgeSupport(q,grad,W,H){
  let tot=0,n=0,minCov=1,covSum=0;
  for(let i=0;i<4;i++){
    const a=q[i],b=q[(i+1)%4],len=dist(a,b),steps=Math.max(10,Math.round(len/4));
    const nx=-(b.y-a.y)/(len+1e-9),ny=(b.x-a.x)/(len+1e-9);
    let hit=0,cnt=0;
    for(let s=1;s<steps;s++){
      const t=s/steps,x=a.x+(b.x-a.x)*t,y=a.y+(b.y-a.y)*t;
      let m=0;
      for(let o=-3;o<=3;o++){const xx=Math.round(x+nx*o),yy=Math.round(y+ny*o);
        if(xx>=0&&yy>=0&&xx<W&&yy<H){const v=grad[yy*W+xx];if(v>m)m=v}}
      tot+=m;n++;cnt++;if(m>70)hit++;
    }
    const cov=cnt?hit/cnt:0;if(cov<minCov)minCov=cov;covSum+=cov;
  }
  return {mean:n?tot/n/255:0,minCov,cov:covSum/4};
}
function textInside(q,pts){
  if(!pts||!pts.length)return 1;let ins=0;
  for(const p of pts){let ok=true;
    for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4];if((b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x)<-2){ok=false;break}}
    // orientación: aceptar ambos sentidos de giro
    if(!ok){ok=true;for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4];if((b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x)>2){ok=false;break}}}
    if(ok)ins++;
  }
  return ins/pts.length;
}

function pushCandidate(cands,q,W,H,grad,tag,textPts){
  if(!q||!isConvex(q)||!angleOk(q))return;
  const fr=quadArea(q)/(W*H);
  if(fr<.12||fr>.985)return;
  const es=edgeSupport(q,grad,W,H),sup=es.mean;
  // proporción plausible de hoja (0.5–2)
  const w=(dist(q[0],q[1])+dist(q[3],q[2]))/2,h=(dist(q[0],q[3])+dist(q[1],q[2]))/2,ar=Math.max(w,h)/Math.min(w,h);
  if(ar>2.4)return;
  // los vértices pegados al borde de la imagen pierden credibilidad (recorte por el marco)
  const ti=textInside(q,textPts);
  const score=(es.minCov*.55+es.cov*.25+sup*.2+Math.min(fr,.9)*.12)*Math.pow(ti,4);
  cands.push({q,score,fr,sup:es.minCov,tag,ti});
}

/* ---- ajuste fino de cada lado al borde real (como un escáner) ---- */
function bil(I,W,H,x,y){
  x=clamp(x,0,W-1.001);y=clamp(y,0,H-1.001);const x0=x|0,y0=y|0,fx=x-x0,fy=y-y0,i=y0*W+x0;
  return (I[i]*(1-fx)+I[i+1]*fx)*(1-fy)+(I[i+W]*(1-fx)+I[i+W+1]*fx)*fy;
}
function fitLine(pts){ // mínimos cuadrados totales con rechazo de atípicos
  let use=pts;
  for(let it=0;it<4;it++){
    let mx=0,my=0;for(const p of use){mx+=p.x;my+=p.y}mx/=use.length;my/=use.length;
    let sxx=0,sxy=0,syy=0;for(const p of use){const dx=p.x-mx,dy=p.y-my;sxx+=dx*dx;sxy+=dx*dy;syy+=dy*dy}
    const th=.5*Math.atan2(2*sxy,sxx-syy),dx=Math.cos(th),dy=Math.sin(th);
    const res=pts.map(p=>Math.abs((p.x-mx)*(-dy)+(p.y-my)*dx));
    const sorted=res.slice().sort((a,b)=>a-b),med=sorted[sorted.length>>1],lim=Math.max(1.2,med*2.2);
    const nu=pts.filter((_,i)=>res[i]<=lim);
    if(nu.length<5)break;
    if(it===3||nu.length===use.length){return {x:mx,y:my,dx,dy,inl:nu.length/pts.length}}
    use=nu;
  }
  return null;
}
function lineX(l1,l2){
  const den=l1.dx*l2.dy-l1.dy*l2.dx;if(Math.abs(den)<1e-6)return null;
  const t=((l2.x-l1.x)*l2.dy-(l2.y-l1.y)*l2.dx)/den;return {x:l1.x+l1.dx*t,y:l1.y+l1.dy*t};
}
function refineQuad(q,I,W,H,band){
  const lines=[];
  for(let i=0;i<4;i++){
    const a=q[i],b=q[(i+1)%4],len=dist(a,b),nx=-(b.y-a.y)/len,ny=(b.x-a.x)/len;
    const N=Math.max(24,Math.round(len/5)),pick=[];
    for(let s=2;s<N-1;s++){
      const t=s/N,x=a.x+(b.x-a.x)*t,y=a.y+(b.y-a.y)*t;
      let best=-1,bo=0,bd=0;
      for(let o=-band;o<=band;o+=.5){
        const d=bil(I,W,H,x+nx*(o+1.6),y+ny*(o+1.6))-bil(I,W,H,x+nx*(o-1.6),y+ny*(o-1.6));
        const sc=Math.abs(d)*(1-.35*Math.abs(o)/band);
        if(sc>best){best=sc;bo=o;bd=d}
      }
      pick.push({x:x+nx*bo,y:y+ny*bo,d:bd,o:bo,sc:best,t});
    }
    // el signo de la transición (papel→mesa) debe ser el mismo en todo el lado
    const pos=pick.filter(p=>p.d>0).length,sign=pos>=pick.length/2?1:-1;
    const pts=[];
    for(const p of pick){
      let best=-1,bo=p.o;
      const t=p.t,x=a.x+(b.x-a.x)*t,y=a.y+(b.y-a.y)*t;
      for(let o=-band;o<=band;o+=.5){
        const d=sign*(bil(I,W,H,x+nx*(o+1.6),y+ny*(o+1.6))-bil(I,W,H,x+nx*(o-1.6),y+ny*(o-1.6)));
        const sc=d*(1-.35*Math.abs(o)/band);if(sc>best){best=sc;bo=o}
      }
      if(best>1.2)pts.push({x:x+nx*bo,y:y+ny*bo});
    }
    if(pts.length<8)return null;
    const L=fitLine(pts);if(!L||L.inl<.55)return null;lines.push(L);
  }
  const out=[];
  for(let i=0;i<4;i++){const c=lineX(lines[(i+3)%4],lines[i]);if(!c)return null;out.push(c)}
  return out;
}

/* Detección: devuelve {quad:[tl,tr,br,bl] en px de la imagen original, conf} o null */
function detect(cv,rgba,w,h){
  const maxS=640,sc=Math.min(1,maxS/Math.max(w,h)),W=Math.round(w*sc),H=Math.round(h*sc);
  const src=new cv.Mat(h,w,cv.CV_8UC4);src.data.set(rgba);
  const small=new cv.Mat();cv.resize(src,small,new cv.Size(W,H),0,0,cv.INTER_AREA);src.delete();
  const rgb=new cv.Mat();cv.cvtColor(small,rgb,cv.COLOR_RGBA2RGB);small.delete();
  const gray=new cv.Mat(),blur=new cv.Mat();
  cv.cvtColor(rgb,gray,cv.COLOR_RGB2GRAY);cv.GaussianBlur(gray,blur,new cv.Size(5,5),0);
  // iluminación aplanada: quita degradados y sombras suaves para ver bordes débiles
  const lg=new cv.Mat(),flat=new cv.Mat(),flb=new cv.Mat();
  cv.GaussianBlur(gray,lg,new cv.Size(0,0),Math.max(W,H)/9);
  cv.divide(gray,lg,flat,128,-1);lg.delete();
  cv.GaussianBlur(flat,flb,new cv.Size(0,0),1.6);
  const mkGrad=(M)=>{
    const gx=new cv.Mat(),gy=new cv.Mat(),ax=new cv.Mat(),ay=new cv.Mat(),gm=new cv.Mat();
    cv.Sobel(M,gx,cv.CV_16S,1,0,3);cv.Sobel(M,gy,cv.CV_16S,0,1,3);
    cv.convertScaleAbs(gx,ax);cv.convertScaleAbs(gy,ay);cv.addWeighted(ax,.5,ay,.5,0,gm);
    const smp=[];for(let i=0;i<W*H;i+=5)smp.push(gm.data[i]);smp.sort((a,b)=>a-b);
    const p98=Math.max(2,smp[Math.floor(smp.length*.98)]);
    const g=new Uint8Array(W*H);for(let i=0;i<W*H;i++)g[i]=Math.min(255,gm.data[i]*255/p98);
    gx.delete();gy.delete();ax.delete();ay.delete();gm.delete();return g;
  };
  const grad=mkGrad(blur),gradF=mkGrad(flb);
  const gradBoth=new Uint8Array(W*H);for(let i=0;i<W*H;i++)gradBoth[i]=Math.max(grad[i],gradF[i]);
  const flI=new Float32Array(W*H);for(let i=0;i<W*H;i++)flI[i]=flb.data[i];
  // bloques de texto (siempre están dentro de la hoja)
  const tmask=new cv.Mat();
  cv.adaptiveThreshold(gray,tmask,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,21,9);
  {const kk=Math.max(9,Math.round(Math.min(W,H)/28))|1,k=cv.getStructuringElement(cv.MORPH_RECT,new cv.Size(kk,Math.max(5,kk>>1)|1));
   cv.morphologyEx(tmask,tmask,cv.MORPH_CLOSE,k);k.delete();
   const k2=cv.getStructuringElement(cv.MORPH_RECT,new cv.Size(7,7));cv.morphologyEx(tmask,tmask,cv.MORPH_OPEN,k2);k2.delete();}
  const textPts=[];for(let y=0;y<H;y+=4)for(let x=0;x<W;x+=4){if(tmask.data[y*W+x])textPts.push({x,y})}
  if(textPts.length>2500){const st=textPts.length/2500,t2=[];for(let i=0;i<2500;i++)t2.push(textPts[Math.floor(i*st)]);textPts.length=0;textPts.push(...t2)}
  const cands=[];
  const add=(q,tag)=>pushCandidate(cands,q,W,H,gradBoth,tag,textPts);
  const addFromMask=(mask,tag,refine)=>{
    const cs=new cv.MatVector(),hi=new cv.Mat();
    cv.findContours(mask,cs,hi,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
    const list=[];for(let i=0;i<cs.size();i++){const c=cs.get(i);list.push({c,a:cv.contourArea(c)})}
    list.sort((p,q)=>q.a-p.a);
    for(const it of list.slice(0,4)){
      if(it.a<W*H*.08)break;
      const q=contourToQuad(cv,it.c);add(q,tag);
      if(refine){
        let r=refineQuad(q,flI,W,H,Math.max(6,Math.round(Math.min(W,H)*.1)));
        if(r){r=refineQuad(r,flI,W,H,Math.max(3,Math.round(Math.min(W,H)*.03)))||r;add(orderQuad(r),tag+'+aj')}
      }
    }
    for(const it of list)it.c.delete();cs.delete();hi.delete();
  };
  // A) bordes de Canny (imagen original y aplanada)
  {
    const med=(()=>{const a=Array.from(blur.data).filter((_,i)=>i%11===0).sort((x,y)=>x-y);return a[a.length>>1]})();
    const k=cv.getStructuringElement(cv.MORPH_RECT,new cv.Size(5,5));
    for(const f of [.5,.9]){
      const e=new cv.Mat();cv.Canny(blur,e,Math.max(10,(1-f*.33)*med*.5),Math.max(30,(1+f*.33)*med),3,true);
      cv.dilate(e,e,k);cv.morphologyEx(e,e,cv.MORPH_CLOSE,k);addFromMask(e,'canny',false);e.delete();
    }
    for(const [lo,hi] of [[5,14],[8,24]]){
      const e=new cv.Mat();cv.Canny(flb,e,lo,hi,3,true);
      cv.dilate(e,e,k);cv.morphologyEx(e,e,cv.MORPH_CLOSE,k);addFromMask(e,'canny-plano',true);e.delete();
    }
    k.delete();
  }
  // B) distancia de color respecto al borde de la foto (la mesa)
  {
    const lab=new cv.Mat();cv.cvtColor(rgb,lab,cv.COLOR_RGB2Lab);
    const bw=Math.max(4,Math.round(Math.min(W,H)*.03)),px=[[],[],[]];
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      if(x<bw||y<bw||x>=W-bw||y>=H-bw){const i=(y*W+x)*3;px[0].push(lab.data[i]);px[1].push(lab.data[i+1]);px[2].push(lab.data[i+2])}}
    const med=a=>{a.sort((x,y)=>x-y);return a[a.length>>1]};
    const m0=med(px[0]),m1=med(px[1]),m2=med(px[2]);
    const dm=new cv.Mat(H,W,cv.CV_8UC1);
    for(let i=0;i<W*H;i++){const d0=lab.data[i*3]-m0,d1=lab.data[i*3+1]-m1,d2=lab.data[i*3+2]-m2;dm.data[i]=Math.min(255,Math.sqrt(d0*d0*.6+d1*d1*2+d2*d2*2)*4)}
    lab.delete();
    const db=new cv.Mat();cv.GaussianBlur(dm,db,new cv.Size(7,7),0);dm.delete();
    const m=new cv.Mat();cv.threshold(db,m,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU);db.delete();
    const k=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(9,9));
    cv.morphologyEx(m,m,cv.MORPH_CLOSE,k);cv.morphologyEx(m,m,cv.MORPH_OPEN,k);k.delete();
    addFromMask(m,'color',true);m.delete();
  }
  // C) brillo (Otsu, ambas polaridades)
  for(const inv of [false,true]){
    const m=new cv.Mat();cv.threshold(blur,m,0,255,(inv?cv.THRESH_BINARY_INV:cv.THRESH_BINARY)+cv.THRESH_OTSU);
    const k=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(9,9));
    cv.morphologyEx(m,m,cv.MORPH_OPEN,k);cv.morphologyEx(m,m,cv.MORPH_CLOSE,k);k.delete();
    addFromMask(m,inv?'dark':'bright',true);m.delete();
  }
  // D) bloque de texto -> hoja aproximada, luego ajuste fino a sus bordes
  {
    const cs=new cv.MatVector(),hi=new cv.Mat();cv.findContours(tmask,cs,hi,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
    let big=null,ba=0;for(let i=0;i<cs.size();i++){const c=cs.get(i),a=cv.contourArea(c);if(a>ba){ba=a;if(big)big.delete();big=c}else c.delete()}
    if(big&&ba>W*H*.04){
      const rr=cv.minAreaRect(big),pts=cv.RotatedRect.points(rr).map(p=>({x:p.x,y:p.y}));
      const o=orderQuad(pts),cx=(o[0].x+o[1].x+o[2].x+o[3].x)/4,cy=(o[0].y+o[1].y+o[2].y+o[3].y)/4;
      for(const ex of [1.16,1.3]){
        const q=o.map(p=>({x:cx+(p.x-cx)*ex,y:cy+(p.y-cy)*ex}));
        let r=refineQuad(q,flI,W,H,Math.max(8,Math.round(Math.min(W,H)*.14)));
        if(r){r=refineQuad(r,flI,W,H,Math.max(3,Math.round(Math.min(W,H)*.03)))||r;add(orderQuad(r),'texto+aj')}
      }
    }
    if(big)big.delete();cs.delete();hi.delete();
  }
  tmask.delete();
  rgb.delete();gray.delete();blur.delete();flat.delete();flb.delete();
  if(!cands.length)return null;
  cands.sort((a,b)=>b.score-a.score);
  const top=cands[0].score;let best=cands[0];
  for(const c of cands){if(c.score>=top-.03&&c.fr>best.fr)best=c}
  // ajuste final fino de las esquinas (ventana estrecha)
  let fq=best.q;
  try{
    const rq=refineQuad(best.q,flI,W,H,Math.max(3,Math.round(Math.min(W,H)*.014)));
    if(rq){const oq=orderQuad(rq),a0=quadArea(best.q),a1=quadArea(oq);
      if(isConvex(oq)&&angleOk(oq)&&Math.abs(a1-a0)/a0<.06)fq=oq}
  }catch(e){}
  best=Object.assign({},best,{q:fq});
  const inv=1/sc;
  return {quad:best.q.map(p=>({x:clamp(p.x*inv,0,w),y:clamp(p.y*inv,0,h)})),conf:best.score,tag:best.tag,support:best.sup,frac:best.fr,cands:cands.map(c=>({tag:c.tag,s:+c.score.toFixed(2),sup:+c.sup.toFixed(2),fr:+c.fr.toFixed(2),q:c.q.map(p=>[Math.round(p.x*inv),Math.round(p.y*inv)])}))};
}

/* Proporciones de papel conocidas: evita que la perspectiva estire el texto */
const PAPERS=[1.4142,1.2941,1.5455,1.6471,1.3333]; // A4, carta, oficio(33/21.35), oficio(35.6/21.6), 4:3
function outSize(q,maxSide){
  let w=(dist(q[0],q[1])+dist(q[3],q[2]))/2,h=(dist(q[0],q[3])+dist(q[1],q[2]))/2;
  const r=Math.max(w,h)/Math.min(w,h);
  for(const p of PAPERS){if(Math.abs(r-p)/p<.035){if(h>=w)h=w*p;else w=h*p;break}}
  const s=Math.min(maxSide/Math.max(w,h),1.25); // no inventar resolución que la foto no tiene
  return [Math.max(16,Math.round(w*s)),Math.max(16,Math.round(h*s))];
}

/* Endereza el documento. Devuelve {data(RGBA),w,h} */
function warp(cv,rgba,w,h,quad,maxSide){
  // recorte levemente hacia adentro para no arrastrar mesa ni sombra del borde
  const cx=(quad[0].x+quad[1].x+quad[2].x+quad[3].x)/4,cy=(quad[0].y+quad[1].y+quad[2].y+quad[3].y)/4;
  quad=quad.map(p=>({x:p.x+(cx-p.x)*.006,y:p.y+(cy-p.y)*.006}));
  const [ow,oh]=outSize(quad,maxSide||3300);
  const src=new cv.Mat(h,w,cv.CV_8UC4);src.data.set(rgba);
  const A=cv.matFromArray(4,1,cv.CV_32FC2,quad.flatMap(p=>[p.x,p.y]));
  const B=cv.matFromArray(4,1,cv.CV_32FC2,[0,0,ow,0,ow,oh,0,oh]);
  const M=cv.getPerspectiveTransform(A,B),dst=new cv.Mat();
  cv.warpPerspective(src,dst,M,new cv.Size(ow,oh),cv.INTER_CUBIC,cv.BORDER_REPLICATE);
  const out={data:new Uint8ClampedArray(dst.data),w:ow,h:oh};
  src.delete();A.delete();B.delete();M.delete();dst.delete();
  return out;
}

/* Mejora tipo Magic Color. mode: 'magic' | 'bw' | 'gray' | 'color' */
function enhance(cv,rgba,w,h,mode){
  const rgba0=new cv.Mat(h,w,cv.CV_8UC4);rgba0.data.set(rgba);
  const rgb=new cv.Mat();cv.cvtColor(rgba0,rgb,cv.COLOR_RGBA2RGB);rgba0.delete();
  // 1) fondo (luz y color del papel) por canal
  const ds=Math.max(1,Math.round(Math.max(w,h)/700));
  const sm=new cv.Mat();cv.resize(rgb,sm,new cv.Size(Math.round(w/ds),Math.round(h/ds)),0,0,cv.INTER_AREA);
  const kr=Math.max(3,Math.round(Math.max(w,h)/ds/60))|1;
  const kern=cv.getStructuringElement(cv.MORPH_ELLIPSE,new cv.Size(kr,kr));
  const bgs=new cv.Mat();cv.dilate(sm,bgs,kern);cv.morphologyEx(bgs,bgs,cv.MORPH_CLOSE,kern);kern.delete();
  cv.GaussianBlur(bgs,bgs,new cv.Size(0,0),Math.max(3,Math.max(w,h)/ds/45));
  const bg=new cv.Mat();cv.resize(bgs,bg,new cv.Size(w,h),0,0,cv.INTER_LINEAR);sm.delete();bgs.delete();
  // 2) normalizar
  const norm=new cv.Mat();cv.divide(rgb,bg,norm,255,-1);rgb.delete();bg.delete();
  // 3) niveles adaptativos
  const g=new cv.Mat();cv.cvtColor(norm,g,cv.COLOR_RGB2GRAY);
  const hist=new Uint32Array(256);let tot=0;for(let i=0;i<w*h;i+=3){hist[g.data[i]]++;tot++}
  let acc=0,lo=0;for(let i=0;i<256;i++){acc+=hist[i];if(acc>=tot*.006){lo=i;break}}
  lo=clamp(lo,10,130);const hi=238;
  // 4) enfoque de texto: máscara de enfoque sobre luminancia, a la escala de los trazos
  // estimar el desenfoque real de la foto (ancho del borde de las letras)
  const gxm=new cv.Mat(),gym=new cv.Mat();cv.Sobel(g,gxm,cv.CV_32F,1,0,3,1/8);cv.Sobel(g,gym,cv.CV_32F,0,1,3,1/8);
  const mags=[];{const ax=gxm.data32F,ay=gym.data32F;for(let i=0;i<w*h;i+=9){mags.push(Math.hypot(ax[i],ay[i]))}}
  gxm.delete();gym.delete();mags.sort((a,b)=>a-b);
  const gmax=mags[Math.floor(mags.length*.995)]||1;
  let ink=lo;{let a2=0;for(let i=0;i<256;i++){a2+=hist[i];if(a2>=tot*.02){ink=i;break}}}
  const contrast=Math.max(40,235-ink);
  const sigEst=clamp(contrast/(gmax*2.5066),.6,6);
  const sig=clamp(sigEst*.8,.7,3.4);
  const gl=new cv.Mat(),gf=new cv.Mat();g.convertTo(gf,cv.CV_32F);
  cv.GaussianBlur(gf,gl,new cv.Size(0,0),sig);
  const gl2=new cv.Mat();cv.GaussianBlur(gf,gl2,new cv.Size(0,0),sig*4);
  const L=gf.data32F,B1=gl.data32F,B2=gl2.data32F;
  const nd=norm.data,out=new Uint8ClampedArray(w*h*4);
  const amt=clamp(.9+sigEst*.9,1.3,3.2)*(mode==='bw'?1.15:1),amt2=.5;
  const rg=255/(hi-lo);
  for(let p=0,i=0;p<w*h;p++,i+=4){
    const l0=L[p];
    // realce a dos escalas (trazo fino + contraste local)
    let l=l0+amt*(l0-B1[p])+amt2*(l0-B2[p]);
    l=(l-lo)*rg;
    let v;
    if(mode==='bw'){v=smooth(l,95,150)}
    else v=smooth(l,28,205);
    const r=nd[p*3],gg=nd[p*3+1],b=nd[p*3+2];
    if(mode==='bw'||mode==='gray'){out[i]=out[i+1]=out[i+2]=v}
    else{
      const mx=Math.max(r,gg,b),mn=Math.min(r,gg,b),chroma=mx-mn;
      const k=mode==='color'?1:clamp((chroma-30)/50,0,1);
      if(k<=0){out[i]=out[i+1]=out[i+2]=v}
      else{ // tinta de color (sello, firma): conserva el tono y suma el detalle nítido
        const dl=l-(l0-lo)*rg; // realce de nitidez (l ya está en escala de niveles)
        const cr=smooth((r-lo)*rg+dl,22,200),cg=smooth((gg-lo)*rg+dl,22,200),cb=smooth((b-lo)*rg+dl,22,200);
        out[i]=(1-k)*v+k*cr;out[i+1]=(1-k)*v+k*cg;out[i+2]=(1-k)*v+k*cb;
      }
    }
    out[i+3]=255;
  }
  g.delete();gl.delete();gl2.delete();gf.delete();norm.delete();
  return {data:out,w,h,blur:sigEst};
}
function smooth(x,a,b){const t=clamp((x-a)/(b-a),0,1);return 255*t*t*(3-2*t)}

const api={detect,warp,enhance,orderQuad,outSize};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.Scan=api;
})(typeof self!=='undefined'?self:this);
