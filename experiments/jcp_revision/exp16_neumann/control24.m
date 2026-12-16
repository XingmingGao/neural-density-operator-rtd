function [a,memory]=control24(d,V,start,route,model,st,memory,screen)
% Additional S1/S2 controls. Contacts are free in the Neumann problem.
% Reuse the main implementation for primary comparison arms.
if nargin<8, screen=false; end
route=string(route);
if ~screen && ismember(route,["rank","poly","tmm","full","half"])
    rule="aa_aitken"; mode=route;
    if ismember(route,["full","half"]), rule=route; mode="tmm"; end
    [a,memory]=solve17(d,V,start,rule,mode,model,st,memory);
    a.fixed=0; a.inner_status="none"; a.inner_updates=0; return
end
assert(ismember(route,["tmm","anchored","tangent","secant","transfer","refined","quad","quad_fno",...
    "fixed1","fixed10","ctrl10","aa_half3","aa_half5","fp_half","fp_full","fp_aa3"]));
timer=tic;
tol=1e-6; cap=201; maxCalls=Inf; if screen, maxCalls=40; end
U=start; n=[]; r=NaN; q=NaN; h=[]; k=0; fallback=false; last=inf; first=NaN;
status="budget"; inner="none"; innerK=0; nn=0; tmm=0; fixed=0;
hist=nan(cap+5,6); states=nan(numel(start),cap+5); count=0;
mesh=[]; tangent=[]; y=[]; prevY=[];
quad=ismember(route,["quad","quad_fno"]);
if quad && ~isempty(memory), mesh=memory.mesh; end
if route=="secant" && numel(memory)>=2
    v=2*memory(end).U-memory(end-1).U;
    if admissible(start,v), U=v; end
elseif any(route==["transfer","refined","quad_fno"])
    if route=="refined" && numel(memory)>=2
        v=extrap([memory.y]);
        if admissible(start,v), U=v; end
    end
    inner="limit20";
    for j=1:20
        nv=net(U);
        if ~valid_n(nv), inner="invalid_density"; break; end
        [dv,rv]=rtd_step(d,U,nv,"N");
        if rv<tol/4, inner="score"; break; end
        [v,h]=mix17(U,dv,h,"aa_aitken",j-1);
        if ~admissible(start,v), inner="guard"; break; end
        U=v; innerK=j;
    end
    y=U; h=[];
    if route~="quad_fno" && ~isempty(memory)
        prevY=[memory.y]; U=U+extrap([memory.U]-prevY);
        if ~admissible(start,U), U=start; end
    end
elseif ismember(route,["fixed1","fixed10","ctrl10"])
    target=10; if route=="fixed1", target=1; end
    inner="fixed";
    for j=1:target
        nv=net(U);
        if ~valid_n(nv), inner="invalid_density"; break; end
        step=rtd_step(d,U,nv,"N"); w=.5;
        if j==1 && route~="ctrl10", w=1; end
        v=U-w*step;
        if ~valid_u(v), inner="out_of_domain"; break; end
        U=v; innerK=j;
    end
    if innerK~=target, status=inner; end
elseif startsWith(route,"fp_")
    % As in the original S1 comparison, pass a finite terminal iterate to
    % TMM even if the neural stage ran out of steps. Record this separately.
    inner="budget";
    for j=0:cap
        nv=net(U);
        if ~valid_n(nv), inner="invalid_density"; U=start; break; end
        [dv,rv,qv]=rtd_step(d,U,nv,"N");
        if rv<tol && abs(qv)<1e-5, inner="pass"; break; end
        if j==cap, break; end
        v=U-(.5+.5*(j==0))*dv; innerK=j+1;
        if ~valid_u(v), inner="out_of_domain"; U=start; break; end
        U=v;
    end
end
switched=U;
while status=="budget"
    if ~valid_u(U), status="out_of_domain"; break; end
    useFixed=quad && ~isempty(mesh) && ~fallback && k<cap;
    if useFixed
        nf=frozen21(d,U,V,mesh); fixed=fixed+1;
        if valid_n(nf)
            [df,rf,qf]=rtd_step(d,U,nf,"N");
            if rf>.45*tol && fixed<=9 && rf<3*last
                [v,h1]=mix17(U,df,h,"aa_aitken",k);
                if admissible(U,v)
                    count=count+1; states(:,count)=U; hist(count,:)=[k,rf,qf,1,tmm,nn];
                    h=h1; U=v; k=k+1; last=rf;
                    continue
                end
            end
        end
        h=[];
    end
    tmm=tmm+1;
    if quad, [n,mesh]=panels21(d,U,V,2); else, n=rtd_density(d,U,V,2); end
    if ~valid_n(n), status="invalid_density"; break; end
    [du,r,q]=rtd_step(d,U,n,"N");
    count=count+1; states(:,count)=U; hist(count,:)=[k,r,q,0,tmm,nn];
    if r<tol && abs(q)<1e-5, status="pass"; break; end
    if k>=cap || tmm>=maxCalls, break; end
    if quad && (k>=10 || r>3*last), fallback=true; end
    if k==0, first=r; end
    if route=="refined" && ~fallback && k==5 && r>max(tol,.2*first)
        fallback=true; U=start; h=[]; continue
    end
    if any(route==["tangent","anchored"]) && ~fallback
        if tmm>=8 || r>2.5*last
            fallback=true; U=start; h=[]; continue
        end
        if route=="tangent", move=low_rank(U,n,du); else, move=anchored(U,n,du); end
        if all(isfinite(move)) && norm(move,inf)<=.08*d.ev
            du=move;
        else
            fallback=true; h=[];
        end
    end
    last=r;
    if any(route==["fixed1","fixed10","ctrl10","fp_half"])
        U=U-.5*du;
    elseif route=="fp_full"
        U=U-du;
    elseif ismember(route,["aa_half3","aa_half5","fp_aa3"])
        if k==0, U=U-(1-.5*(route=="fp_aa3"))*du;
        else, [U,h]=aa_half(U,du,h,3+2*(route=="aa_half5")); end
    else
        [U,h]=mix17(U,du,h,"aa_aitken",k);
    end
    k=k+1;
end
if status=="pass"
    if quad
        memory=struct('mesh',{mesh});
    elseif ismember(route,["transfer","refined","secant"])
        memory=[memory,struct('U',U,'y',y)];
        memory=memory(max(1,end-1-(route=="refined")):end);
    end
end
elapsed=toc(timer); audit=NaN; aq=NaN; endpoint=[];
if status=="pass"
    if quad && (screen || V<=.02)
        assert(isequal(n,rtd_density(d,U,V,2)),'Mesh companion changed the adaptive result');
    end
    n3=rtd_density(d,U,V,3);
    [du3,audit,aq]=rtd_step(d,U,n3,"N");
    if audit>=tol || abs(aq)>=1e-5 || norm(du-du3,inf)/(2*d.q)>=1e-7, status="audit_failed"; end
end
if status=="pass", endpoint=endpoint16(d,U,V); else, memory=[]; end
a=struct('V',V,'ef',d.E_f,'route',route,'start',start,'switch_U',switched,'U',U,'n',n,...
    'r',r,'net',q,'audit',audit,'auditNet',aq,'status',status,'ok',status=="pass",...
    'updates',k,'fallback',fallback,'fixed',fixed,'TMM',tmm,'NN',nn,'seconds',elapsed,...
    'inner_status',inner,'inner_updates',innerK,'trace',hist(1:count,:),'states',states(:,1:count),'endpoint',endpoint);
    function z=net(u)
        nn=nn+size(u,2); z=call16(model,features16(d,u,V,st),st).';
    end
    function yes=valid_u(u)
        yes=all(isfinite(u)) && max(abs(u))<=1.5*d.ev && abs(u(end)-u(1))<real(d.E_max);
    end
    function yes=admissible(u,v)
        yes=valid_u(v) && max(abs(u-v))<.08*d.ev;
    end
    function yes=valid_n(z)
        yes=all(isfinite(z)) && all(z>=0) && max(z)>0 && max(z)<=1000*d.F0;
    end
    function move=anchored(u0,n0,step)
        off=n0-net(u0); u1=u0-step; history=[];
        if ~valid_u(u1), move=nan(size(u0)); return; end
        for iter=1:9
            nt=max(0,net(u1)+off);
            if ~valid_n(nt), break; end
            [dc,rc]=rtd_step(d,u1,nt,"N");
            if rc<tol/4, break; end
            [trial,history]=mix17(u1,dc,history,"aa_aitken",iter-1);
            if ~admissible(u0,trial), break; end
            u1=trial;
        end
        move=u0-u1;
    end
    function move=low_rank(u0,n0,step)
        % The trial basis has zero endpoint increments, but the base solve
        % and the low-rank inverse update act on all 136 unknowns.
        N=numel(u0);
        if isempty(tangent)
            Z=zeros(N,8);
            Z(2:end-1,:)=sqrt(2/(N-1))*sin(pi*((1:N-2)'*(1:8))/(N-1));
            assert(norm(Z'*Z-eye(8),inf)<1e-12);
            scale=.0002*d.ev./max(abs(Z),[],1);
            values=net([u0+Z.*scale,u0-Z.*scale]);
            tangent=struct('Z',Z,'D',(values(:,1:8)-values(:,9:16))./(2*scale));
        end
        Z=tangent.Z;
        add=d.q^2*(tangent.D+n0/d.kt.*Z);
        coef=d.varepsilon(1)/d.delta_x^2;
        B=coef*spdiags(repmat([1 -2 1],N,1),-1:1,N,N)-spdiags(d.q^2*n0/d.kt,0,N,N);
        B(1,2)=2*coef; B(end,end-1)=2*coef;
        W=B\add; small=eye(8)+Z'*W;
        if ~all(isfinite(small),'all') || rcond(small)<eps, move=nan(size(step)); return; end
        move=step-W*(small\(Z'*step));
        if screen
            assert(norm((B+add*Z')*move-B*step,inf)<1e-9*max(1,norm(B*step,inf)));
        end
    end
end

function value=extrap(X)
value=X(:,end);
if size(X,2)<2, return; end
delta=value-X(:,end-1); value=value+delta;
if size(X,2)>2
    change=delta-X(:,end-1)+X(:,end-2);
    if norm(change)>0, value=value+min(1,norm(delta)/(2*norm(change)))*change; end
end
end

function [next,H]=aa_half(U,du,H,m)
G=U-.5*du; next=G;
if isempty(H), H=struct('G',G,'F',G-U); return; end
H.G=[H.G G]; H.F=[H.F G-U];
H.G=H.G(:,max(1,end-m):end); H.F=H.F(:,max(1,end-m):end);
D=diff(H.F,1,2); B=D'*D;
if trace(B)>0 && all(isfinite(B),'all')
    coef=(B+1e-12*trace(B)*eye(size(B)))\(D'*H.F(:,end));
    trial=G-diff(H.G,1,2)*coef;
    if all(isfinite(trial)), next=trial; else, H=[]; end
end
end
