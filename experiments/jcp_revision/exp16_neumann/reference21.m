function reference21(kind)
% Reference half and AA endpoints are separate data, never silently shared.
p=config17; kind=string(kind); smoke=kind=="trial";
assert(ismember(kind,["trial","half","aa","ood"]));
folder=fullfile(p.root,'run06','response');
out=fullfile(folder,kind); if ~isfolder(out), mkdir(out); end
if smoke
    P=table([0;0;0],[0;300;410],["half";"aa";"ood"],'VariableNames',{'curve','mV','role'});
else
    assert(isfile(fullfile(folder,'trial','complete.mat')));
    stamp=p; stamp.data=folder;
    freeze16(stamp,"response",["plan21","reference21","panels21","linear21","frozen21",...
        "rtd_device","rtd_step","rtd_density","rtd_wave","transport_frame","config16","config17"]);
    P=plan21(p,kind);
end
file=fullfile(out,'plan.csv');
if isfile(file), assert(isequal(readtable(file,'TextType','string'),P)); else, writetable(P,file); end
h=1e-5; T=table; ef=NaN;
for i=1:height(P)
    c=P.curve(i); b=P.mV(i); V=b/1000;
    if p.ef(c+1)~=ef, ef=p.ef(c+1); d=rtd_device(ef); end
    source=kind; if smoke, source=P.role(i); end
    if source=="half"
        t=load(fullfile(p.original,'paths','coarse','TMM',"c"+c,sprintf('b%03d.mat',b)));
        a=t.a; ok=a.passed; a.start=a.us(:,1);
    elseif source=="aa"
        t=load(fullfile(p.data,'mixed','core','TMM__aa_aitken__tmm',sprintf('c%d_b%03d.mat',c,b)));
        a=t.a; ok=a.ok;
    else
        t=load(fullfile(p.root,'run03','ood','full','TMM',"c"+c,sprintf('ood_b%03d.mat',b)));
        a=t.a; ok=a.ok;
    end
    assert(a.V==V && t.job=="TMM");
    f=char(fullfile(out,sprintf('c%d_b%03d.mat',c,b)));
    if isfile(f)
        s=load(f);
        assert(s.source==source && isequal(s.U,a.U) && s.h==h && s.row.ok==ok);
        row=s.row;
    else
        clock=tic; z=[];
        row=table(c,b,source,ok,a.status,'VariableNames',{'curve','mV','source','ok','status'});
        for name=["nodes","replay","density_refine","rho","rho_full","rho_stopped","norm2","normInf",...
                "condJ","mb","slow_dim","rho_gap","proj_defect","init_slow","lr_freeze","lr_adapt",...
                "mid_adapt","shift_rel","r_frozen","q_frozen","seconds"]
            row.(name)=NaN;
        end
        if ok
            assert(a.r<1e-6 && abs(a.net)<1e-5 && a.audit<1e-6 && abs(a.auditNet)<1e-5);
            [row,z]=response(d,a.U,V,h,a.start,row);
        end
        row.seconds=toc(clock);
        save16(f,struct('z',z,'source',source,'U',a.U,'ef',ef,'start',a.start,'h',h,'row',row));
    end
    T=[T;row]; %#ok<AGROW>
    if mod(i,5)==0 || smoke || i==height(P)
        writetable(T,fullfile(out,'metrics.csv'));
        fprintf('%s %d/%d c%d %d mV %s rho %.5g replay %.3g dt %.2fs\n',...
            kind,i,height(P),c,b,row.status,row.rho,row.replay,row.seconds);
    end
end
disp(T(1:min(3,height(T)),:));
save16(char(fullfile(out,'complete.mat')),struct('time',datetime('now'),'kind',kind,'plan',P,'metrics',T));
fprintf('REFERENCE_COMPLETE %s\n',kind);
end

function [row,z]=response(d,U,V,h,start,row)
[n,mesh]=panels21(d,U,V,2);
n0=rtd_density(d,U,V,2);
assert(isequal(n,n0),'Panel companion no longer matches level 2');
for j=1:2, assert(abs(sum(mesh{j}(:,2))-1)<1e-12); end
row.nodes=size(mesh{1},1)+size(mesh{2},1);
row.replay=norm(frozen21(d,U,V,mesh)-n)/norm(n);
assert(row.replay<1e-11,'Frozen quadrature does not reproduce nominal density');
row.density_refine=norm(rtd_density(d,U,V,3)-n)/norm(n);
N=d.J+1; D=nan(N); I=eye(N);
for k=1:N
    D(:,k)=cd(@(u) frozen21(d,u,V,mesh),U,I(:,k),h);
end
assert(all(isfinite(D),'all'));
z=linear21(d,U,n,D,true);
z.mesh=mesh;
for k=["rho","rho_full","rho_stopped","norm2","normInf","condJ","mb","slow_dim","rho_gap","proj_defect"]
    row.(k)=z.(k);
end
row.r_frozen=z.r; row.q_frozen=z.net;
if norm(start-U)>0, row.init_slow=norm(z.P*(start-U))/norm(start-U); end
% End columns move the band-edge threshold. Compare both the difference
% step and adaptive-node sensitivity, without replacing the primary columns.
ix=[1 d.J2 N]; z.probe=ix;
for k=1:numel(ix)
    dir=I(:,ix(k));
    z.halfh(:,k)=cd(@(u) frozen21(d,u,V,mesh),U,dir,h/2);
    z.adaptive(:,k)=cd(@(u) rtd_density(d,u,V,3),U,dir,h);
end
lr=[1 3];
row.lr_freeze=norm(z.halfh(:,lr)-D(:,ix(lr)),2)/norm(D(:,ix(lr)),2);
row.lr_adapt=norm(z.adaptive(:,lr)-D(:,ix(lr)),2)/norm(z.adaptive(:,lr),2);
row.mid_adapt=norm(z.adaptive(:,2)-D(:,ix(2)))/norm(z.adaptive(:,2));
% A common translation changes the reservoir occupations, not the shape.
z.shift=cd(@(u) frozen21(d,u,V,mesh),U,ones(N,1),h);
row.shift_rel=norm(sum(D,2)-z.shift)/norm(z.shift);
end

function x=cd(fun,U,v,h)
x=(fun(U+h*v)-fun(U-h*v))/(2*h);
end
