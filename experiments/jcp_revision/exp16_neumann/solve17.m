function [rec,history]=solve17(d,V,start,rule,route,model,st,history)
% Strict endpoints are tested with the unmixed correction AND global charge.
clock=tic; U=start; H=[]; tmm=0; nn=0; k=0; trials=0; accepted=0;
tol=1e-6; maxk=201; status="budget"; fallback=false; switched=[]; nstep=0;
trace=nan(maxk+3,6); us=nan(numel(U),maxk+3); cnt=0;
pure=route=="pure"; warm=startsWith(route,"warm"); ranking=ismember(route,["rank","poly"]);
if ranking && numel(history)>=2
    vs=start; a=history(end).U; b=history(end-1).U; vs(:,end+1)=2*a-b;
    if numel(history)>2, vs(:,end+1)=3*a-3*b+history(end-2).U; end
    if numel(history)>3, vs(:,end+1)=4*a-6*b+4*history(end-2).U-history(end-3).U; end
    good=all(isfinite(vs),1) & max(abs(vs-start),[],1)<.08*d.ev;
    vs=vs(:,good);
    if route=="poly"
        U=vs(:,end);
    else
        D=history(end).defect; slope=D-history(end-1).defect;
        if numel(history)>2
            last=history(end-1).defect-history(end-2).defect;
            slope=(last.*slope>0).*sign(slope).*min(abs(last),abs(slope));
        end
        vals=net(vs)+D+slope;
        scores=inf(1,size(vs,2));
        for i=1:size(vs,2)
            nd=max(0,vals(:,i));
            if valid_n(nd), [~,scores(i)]=rtd_step(d,vs(:,i),nd,"N"); end
        end
        [~,ix]=min(scores); U=vs(:,ix);
    end
end
if warm, threshold=10^(-str2double(extractAfter(route,"warm"))); end
if ~warm, switched=U; end
initial=NaN; r=NaN; q=NaN; n=[]; du=[];
while true
    if ~valid_u(U), status="out_of_domain"; break; end
    neural=pure || warm;
    if neural, n=net(U); else, n=transport(U); end
    if ~valid_n(n), status="invalid_density"; break; end
    [du,r,q]=rtd_step(d,U,n,"N");
    cnt=cnt+1; us(:,cnt)=U; trace(cnt,:)=[k,r,q,NaN,neural,tmm];
    if warm && r<threshold
        switched=U; warm=false; H=[]; nstep=k; continue
    end
    if ~warm && r<tol && abs(q)<1e-5, status="pass"; break; end
    if k>=maxk, break; end
    if ranking
        if k==0, initial=r; end
        if k==5 && ~fallback && r>max(tol,.2*initial)
            fallback=true; U=start; H=[]; continue
        end
    end
    [base,Hb,w]=mix17(U,du,H,rule,k);
    if route=="gd" && 2*w*r>50*tol
        pool=[.5 .8 1]; if k==0, pool=[pool 1.2]; end
        candidates=U-du*pool; score=inf(size(pool)); vals=net(candidates);
        for j=1:numel(pool)
            if valid_n(vals(:,j)) && valid_u(candidates(:,j))
                [~,score(j)]=rtd_step(d,candidates(:,j),vals(:,j),"N");
            end
        end
        [value,idx]=min(score); trials=trials+1;
        if isfinite(value) && value<=.98*score(pool==w)
            base=candidates(:,idx); w=pool(idx); accepted=accepted+1;
        end
    end
    dc=route=="dc" && r>20*tol;
    cc=route=="cc" && k==0;
    if (dc || cc) && k+5+5*cc<=maxk
        trials=trials+1;
        offset=0; if dc, offset=n-net(U); end
        v=U; hh=[]; previous=inf; taken=0;
        for j=1:5+5*cc
            nv=max(0,net(v)+offset);
            if ~valid_n(nv), break; end
            [dv,rv]=rtd_step(d,v,nv,"N");
            if dc && rv>5*max(previous,tol), break; end
            if rule=="half", y=v-.5*dv; else, [y,hh]=mix17(v,dv,hh,rule,j-1); end
            if ~valid_u(y), break; end
            v=y; previous=rv; taken=j;
        end
        if (cc && taken==10) || (dc && taken>0)
            nt=transport(v);
            [dt,rt,qt]=rtd_step(d,v,nt,"N");
            if rt<=.98*r
                accepted=accepted+1; k=k+taken; U=v; H=[];
                if rt<tol && abs(qt)<1e-5
                    status="pass"; r=rt; q=qt; n=nt; du=dt;
                    cnt=cnt+1; us(:,cnt)=U; trace(cnt,:)=[k,r,q,NaN,0,tmm]; break
                end
                if k>=maxk, r=rt; q=qt; break; end
                [base,Hb,w]=mix17(v,dt,[],rule,k);
                if rule=="half" && cc, base=v-dt; w=1; end
                cnt=cnt+1; us(:,cnt)=U; trace(cnt,:)=[k,rt,qt,w,0,tmm];
            end
        end
    end
    trace(cnt,4)=w; U=base; H=Hb; k=k+1;
end
if ranking && status=="pass"
    defect=[]; if route=="rank", defect=n-net(U); end
    history=[history,struct('U',U,'defect',defect)];
    history=history(max(1,end-3):end);
end
elapsed=toc(clock); audit=NaN; aq=NaN;
if status=="pass" && ~pure
    n3=rtd_density(d,U,V,3);
    [du3,audit,aq]=rtd_step(d,U,n3,"N");
    if audit>=tol || abs(aq)>=1e-5 || norm(du-du3,inf)/(2*d.q)>=1e-7, status="audit_failed"; end
end
e=[];
if status=="pass"
    e=endpoint16(d,U,V);
else
    history=[];
end
rec=struct('ef',d.E_f,'V',V,'rule',rule,'route',route,'start',start,'U',U,...
    'switch_U',switched,'warm_steps',nstep,'status',status,'ok',status=="pass",'n',n,...
    'r',r,'net',q,'audit',audit,'auditNet',aq,'updates',k,'TMM',tmm,'NN',nn,...
    'seconds',elapsed,'trials',trials,'kept',accepted,'fallback',fallback,...
    'trace',trace(1:cnt,:),'states',us(:,1:cnt),'endpoint',e);
    function b=valid_u(u)
        b=all(isfinite(u)) && max(abs(u))<=1.5*d.ev && abs(u(end)-u(1))<real(d.E_max);
    end
    function b=valid_n(nd)
        b=all(isfinite(nd)) && all(nd>=0) && max(nd)>0 && max(nd)<=1000*d.F0;
    end
    function y=net(u)
        nn=nn+size(u,2);
        y=call16(model,features16(d,u,V,st),st).';
    end
    function y=transport(u)
        tmm=tmm+1; y=rtd_density(d,u,V,2);
    end
end
