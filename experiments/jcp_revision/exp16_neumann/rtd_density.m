function [n,nodes] = rtd_density(d,U,bias,level)
% Integrate in incident wave number. Split at both band edges and resolve
% narrow peaks below the left edge using real auxiliary solutions.
[v,muL,muR]=transport_frame(d,U,bias);
assert(v(1)==0 && abs(v(end))<real(d.E_max));
if level==1
    m=12; p=6; probe=384; rtol=8e-6; atol=2e-11;
elseif level==2
    m=40; p=9; probe=1024; rtol=5e-7; atol=1e-12;
elseif level==4
    m=64; p=8; probe=6144; rtol=2e-7; atol=3e-13;
else
    m=83; p=10; probe=4096; rtol=1e-7; atol=2e-13;
end
e=real(d.E_max);
edge=sqrt(abs(v(end))/e);
km=sqrt(d.kin*d.E_max);
pref=km*d.m1*d.kt/(2*pi^2*d.h_bar^2);
n=zeros(d.J+1,1); nodes=0;
for right=[false true]
    mu=muL;
    if right, mu=muR-v(end); end
    if (right && v(end)<0) || (~right && v(end)>0)
        V=(v(1:end-1)+d.VR_intal(1:end-1)+v(2:end)+d.VL_intal(2:end))/2;
        if ~right, V=flipud(V)-v(end); end
        extra=peak_grid(d,V,abs(v(end)),probe);
        edges=unique([linspace(0,edge,2*m+1),linspace(edge,1,m+1),edge*extra]);
    else
        edges=linspace(0,1,2*m+1);
    end
    if level==4
        % Independent quadrature: additional threshold and log-T panels.
        h=10.^(-11:-2);
        edges=[edges,h,edge-h,edge+h];
        if ~right
            tt=linspace(1e-8,1,4097);
            [~,Tr]=rtd_wave(d,v,d.E_max*tt.^2,false,false);
            ix=find(abs(diff(log(max(realmin,Tr))))>.35);
            edges=[edges,tt(ix),tt(ix+1)];
        end
        edges=unique(edges(edges>=0 & edges<=1));
    end
    a=edges(1:end-1); b=edges(2:end);
    for depth=0:36
        low=panel(d,v,right,mu,p,a,b,pref,level==4);
        high=panel(d,v,right,mu,2*p,a,b,pref,level==4);
        nodes=nodes+numel(a)*3*p;
        err=max(abs(high-low),[],1);
        assert(all(isfinite(err)) && nodes<400000,'Invalid quadrature.');
        more=err>atol+rtol*max(abs(high),[],1);
        n=n+sum(high(:,~more),2);
        if ~any(more), break; end
        assert(depth<36,'Unresolved panel at maximum depth.');
        a=a(more); b=b(more); mid=.5*(a+b);
        a=[a mid]; b=[mid b];
    end
end
assert(all(isfinite(n)) && all(n>=0));
end

function y=panel(d,v,right,mu,p,a,b,pref,legacy)
[x,w]=legendre01(p);
span=b-a; t=a+x.*span;
E=d.E_max*(t(:).^2);
if legacy
    P=zeros(numel(E),d.J+1);
    args={d.VR_intal+v,d.VL_intal+v,d.m,d.J,v(end),d.h_bar,d.b};
    for k=1:numel(E)
        if right
            wave=sequationrl(d.m1,d.m2,E(k)+v(end),args{:});
        else
            wave=sequation(d.m1,d.m2,E(k),args{:});
        end
        P(k,:)=abs(wave(:)).^2;
    end
else
    P=rtd_wave(d,v,E,right,true);
end
occ=log(1+exp((mu-E)/d.kt));
coef=real(pref*occ).*repmat(w,numel(a),1);
y=reshape(wideSum(P,coef,p),numel(a),[]).'.*span;
end

function z=wideSum(P,coef,p)
z=sum(reshape(P.*coef,p,[]),1);
end

function [x,w]=legendre01(p)
persistent X W
if isempty(X), X=cell(20,1); W=X; end
if isempty(X{p})
    j=1:p-1; b=j./sqrt(4*j.^2-1);
    [Q,L]=eig(diag(b,1)+diag(b,-1),'vector');
    X{p}=(L+1)/2; W{p}=Q(1,:)'.^2;
end
x=X{p}; w=W{p};
end

function t=peak_grid(d,V,drop,probe)
z=linspace(0,1,probe+1);
Y=edge_values(d,V,drop,z);
[row,idx]=find(Y(:,1:end-1).*Y(:,2:end)<=0);
if isempty(idx), t=[]; return; end
a=z(idx); b=z(idx+1); row=row(:)';
ind=row+2*(0:numel(a)-1);
fa=Y(row+2*(idx(:)'-1));
for k=1:38
    mid=(a+b)/2;
    val=edge_values(d,V,drop,mid);
    left=fa.*val(ind)>0;
    a(left)=mid(left); b(~left)=mid(~left);
end
t=sort((a+b)/2);
near=find(diff(t)<1e-3);
if ~isempty(near)
    r=t(unique([near near+1]));
    h=10.^(-11:2:-3);
    ext=r(:)+[-h h];
    t=[t,reshape(ext(ext>0 & ext<1),1,[])];
end
end

function Y=edge_values(d,V,drop,t)
E=drop*(t.^2-1);
p=ones(size(t)); g=sqrt(-d.kin*E);
for j=1:numel(V)
    z=d.kin*(E-V(j));
    h=sqrt(z);
    co=real(cos(d.delta_x*h));
    si=real(sin(d.delta_x*h)./h);
    si(z==0)=d.delta_x;
    old=p;
    p=co.*p+si.*g;
    g=co.*g-z.*si.*old;
end
Y=[p;g];
end
