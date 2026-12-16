function a=local_root(d,V,U0,bc,A,radius)
% Finite-difference response and rank-one updates in the interior (D)
% or on all nodes (N). Limit the distance from the supplied predictor.
if bc=="D"
    U0([1 end])=[0;-d.q*V]; ids=2:d.J;
else
    ids=1:d.J+1;
end
x0=U0(ids)*1000/d.ev;
x=x0;
[f,q]=F(x,d,V,U0,ids,bc);
history=[]; refresh=0;
for it=1:24
    history(end+1,:)=[it,norm(f,inf)*500,q,norm(f),refresh]; %#ok<AGROW>
    if norm(f,inf)*500<.55 && (bc=="D" || abs(q)<7e-6), break; end
    new=isempty(A);
    if new
        if refresh==2, break; end
        N=numel(x); step=1e-5; A=zeros(N);
        for k=1:N
            y=x; y(k)=y(k)+step;
            A(:,k)=(F(y,d,V,U0,ids,bc)-f)/step;
        end
        refresh=refresh+1;
    end
    if rcond(A)<1e-12, A=[]; continue; end
    dx=-(A\f);
    dx=dx/max(1,norm(dx,inf)/min(radius,4));
    success=false;
    for j=0:6
        z=dx/(2^j);
        if norm(x+z-x0,inf)>radius || norm(z)<1e-13, continue; end
        [g,qg]=F(x+z,d,V,U0,ids,bc);
        if norm(g)<norm(f)
            A=A+((g-f-A*z)*z')/(z'*z);
            x=x+z; f=g; q=qg; success=true; break
        end
    end
    if ~success
        if new, break; end
        A=[];
    end
end
U=U0; U(ids)=x*d.ev/1000;
n=rtd_density(d,U,V,3);
[du,r,net]=rtd_step(d,U,n,bc);
gap=norm(du(ids)/d.ev*1000-f,inf)*500;
ok=r<1e-6 && norm(f,inf)*500<1 && gap<.1 && (bc=="D" || max(abs([net q]))<1e-5);
J=NaN; Jhalf=NaN;

a=struct('V',V,'U',U,'U0',U0,'bc',bc,'A',A,'history',history,'r',r,'net',net,...
    'gap_uV',gap,'passed',ok,'J',J,'Jhalf',Jhalf,'curve',d.curve);
end

function [f,q]=F(x,d,V,U0,ids,bc)
u=U0; u(ids)=x*d.ev/1000;
n=rtd_density(d,u,V,2);
[du,~,q]=rtd_step(d,u,n,bc);
f=1000*du(ids)/d.ev;
end
