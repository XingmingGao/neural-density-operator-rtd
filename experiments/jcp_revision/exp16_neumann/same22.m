function out=same22(smoke)
% Repeat the original 20 conditions, with five equally spaced *updates*
% from each new trajectory. No potential is advanced from a stopped state.
if nargin<1, smoke=false; end
p=config17; mode="full"; if smoke, mode="trial"; end
root=fullfile(p.root,'run06','same');
if ~smoke, assert(isfile(fullfile(root,'trial','pass.mat'))); end
out=fullfile(root,mode); if ~isfolder(out), mkdir(out); end
if ~smoke
    seal=p; seal.data=root;
    freeze16(seal,"probe",["same22","features16","network17","network16","rtd_step","rtd_density",...
        "rtd_wave","rtd_device","call16","transport_frame"]);
end
old=readtable(fullfile(p.base,'data','p1_same_state_probe','tables','p1_selection_manifest.csv'),...
    'TextType','string','VariableNamingRule','preserve');
[valid,cidx]=ismember(round(old.ef*1e6),round(p.ef*1e6));
assert(all(valid) && height(old)==100);
design=unique([cidx(:)-1,round(old.bias_voltage*1000)],'rows');
assert(height(design)==20 && all(ismember(design(:,1),0:3)));
if smoke, design=design([1,3,5],:); end
s=load(fullfile(p.original,'dataset.mat'),'st'); st=s.st;
T=table; A=table; C=table; allratios=table;
for c=0:3
    for b=0:10:350
        if smoke && ~ismember([c b],design,'rows'), continue; end
        a=read_a(p,c,b);
        step=vecnorm(diff(a.us,1,2),inf,1);
        w=a.hist(1:end-1,4);
        ix=find(diff(w)==0);
        assert(all(step(ix)>0));
        chi=step(ix+1)./step(ix);
        count=numel(ix);
        allratios=[allratios;table(repmat(c,count,1),repmat(b,count,1),ix-1,w(ix),chi(:),...
            'VariableNames',{'curve','mV','k','alpha','ratio'})]; %#ok<AGROW>
    end
end
jobs=["MLP_49","FNO_50","C_50"];
for job=jobs
    model=network17(job,false); last=-1;
    for j=1:height(design)
        c=design(j,1); b=design(j,2); V=b/1000;
        if c~=last
            d=rtd_device(p.ef(c+1)); last=c;
            N=d.J+1; a0=d.varepsilon(1)/d.delta_x^2;
            L=a0*full(spdiags(repmat([1 -2 1],N,1),-1:1,N,N));
            L(1,2)=2*a0; L(N,N-1)=2*a0;
            S=eye(N); S(:,1)=S(:,1)-1;
        end
        a=read_a(p,c,b);
        ix=round(linspace(1,a.updates,5));
        assert(numel(unique(ix))==5 && all(ix<size(a.us,2)));
        Q=table;
        for pos=1:5
            i=ix(pos); U=a.us(:,i); n=a.ns(:,i); alpha=a.hist(i,4);
            x=features16(d,U,V,st); [y,raw]=call16(model,x,st); nh=y.';
            q2=d.q^2; beta=q2/d.kt; B=L-diag(beta*nh);
            du=rtd_step(d,U,n,"N");
            dh=rtd_step(d,U,nh,"N");
            W=U-alpha*du; Wh=U-alpha*dh;
            assert(norm(W-a.us(:,i+1),inf)<1e-13);
            delta=nh-n;
            test=B\((q2+beta*du).*delta);
            assert(norm(dh-du-test)<1e-10*max(1,norm(dh-du)));
            common=abs(alpha)*(q2+beta*norm(du,inf))*norm(delta);
            bound=norm(B\eye(N),2)*common;
            vbound=norm(S/B,2)*common;
            u=norm(W-Wh); v=norm(S*(W-Wh)); assert(norm(S*W)>0);
            assert(u<=bound+1e-13 && v<=vbound+1e-13);
            Q=[Q;table(job,c,b,pos,i-1,a.updates,alpha,norm(delta)/norm(n),...
                abs(d.w'*delta)/(d.w'*n),nnz(raw<0),v/norm(S*W),norm(S*(W-Wh),inf)/d.ev,...
                u/norm(W),u,bound,u/bound,v,vbound,v/vbound,...
                'VariableNames',{'job','curve','mV','order','step','updates','alpha','n_rel','Q_rel',...
                'neg','shape_rel','shape_max_eV','absolute_rel','absolute_2','bound','bound_fraction',...
                'shape_2','shape_bound','shape_fraction'})]; %#ok<AGROW>
        end
        T=[T;Q]; %#ok<AGROW>
        A=[A;table(job,c,b,median(Q.n_rel),median(Q.shape_rel),median(Q.shape_max_eV),...
            'VariableNames',{'job','curve','mV','n_rel','shape_rel','shape_max_eV'})]; %#ok<AGROW>
    end
    X=T(T.job==job,:); Y=A(A.job==job,:);
    rho=corr(X.n_rel,X.shape_rel,'Type','Spearman');
    C=[C;table(job,height(X),height(Y),median(Y.n_rel),median(Y.shape_rel),median(Y.shape_max_eV),...
        rho,max(X.bound_fraction),max(X.shape_fraction),'VariableNames',{'job','states','conditions',...
        'median_n','median_shape','median_max_eV','spearman','max_fraction','max_shape_fraction'})]; %#ok<AGROW>
end
q=allratios.ratio;
[peak,where]=max(q);
sec=table(numel(q),nnz(q<1),median(q),prctile(q,90),peak,...
    allratios.curve(where),allratios.mV(where),allratios.k(where),...
    'VariableNames',{'pairs','below_one','median','p90','max','curve','mV','k'});
disp(C); disp(sec);
writetable(T,fullfile(out,'detail.csv')); writetable(A,fullfile(out,'conditions.csv'));
writetable(C,fullfile(out,'summary.csv')); writetable(allratios,fullfile(out,'secants.csv'));
writetable(sec,fullfile(out,'ratio_stats.csv'));
save16(char(fullfile(out,'pass.mat')),struct('time',datetime('now'),'smoke',smoke,'design',design,'stats',C));
end

function a=read_a(p,c,b)
t=load(fullfile(p.original,'paths','coarse','TMM',"c"+c,sprintf('b%03d.mat',b)),'a','ef','V');
assert(t.ef==p.ef(c+1) && t.V==b/1000 && t.a.passed && t.a.updates+1==size(t.a.us,2));
a=t.a;
end
