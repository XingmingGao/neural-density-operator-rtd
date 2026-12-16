function collect20(job,smoke)
% Regenerate on-policy data only at training cases. No held-out state
% (even an unlabelled one) is used for bias continuation.
job=string(job); assert(ismember(job,["FNO_50","MLP_49"]));
if nargin<2, smoke=false; end
p=config17; main=p.original;
if job=="MLP_49", main=p.data; end
manifest=fileread(fullfile(main,'models',job,'done.json'));
meta=jsondecode(manifest); assert(meta.epochs==1500 && string(meta.key.job)==job);
source=load(fullfile(p.original,'dataset.mat'),'st','group','id','step','X','Y','n','left');
cases=readtable(fullfile(p.original,'coverage.csv'),'TextType','string');
plan=case_plan(p);
assert(isequal(cases(:,1:3),plan(:,1:3)));
pool=find(cases.split=="train" & cases.kept>0 & cases.mV<=350);
assert(isequal(intersect(find(cases.mV<=350),unique(source.id(source.group==1))),pool));
assert(isempty(intersect(pool,source.id(source.group~=1))));
assert(isempty(intersect(cases.id(pool),round(1e6*p.ef))));
assert(nnz(source.group==1)==11067);
folder=fullfile(p.root,'run05','collect');
part="full";
if smoke, part="trial"; pool=pool(1:3); end
out=fullfile(folder,part,job); if ~isfolder(out), mkdir(out); end
proof=struct('manifest',manifest,'pool',pool,'st',source.st,'job',job);
if ~smoke
    assert(isfile(fullfile(folder,'trial',job,'pass.mat')));
    p.data=folder;
    freeze16(p,"collector",["collect20","case_plan","iterate16","features16","transport_frame",...
        "rtd_device","rtd_step","rtd_density","rtd_wave","network17","network16","call16","config16","config17"]);
end
f=char(fullfile(out,'manifest.mat'));
if isfile(f), assert(isequaln(proof,load(f))); else, save16(f,proof); end
model=network17(job,false); st=source.st;
E=cases.id(pool); N=numel(pool);
X=cell(N,1); n=X; steps=X; last_step=X; ids=X; ok=X; left=X;
summary=table; total=0;
for j=1:N
    k=pool(j); ef=E(j)/1e6; b=cases.mV(k); V=b/1000;
    if j==1 || E(j-1)~=E(j)
        d=rtd_device(ef); prev=zeros(size(d.x)); last=0;
        % Check that the original five features can be reproduced.
        idx=find(source.id==k,1);
        U=reshape(source.X(idx,1,:),[],1)*st.scale(1)+source.left(idx);
        feat=features16(d,U,V,st);
        assert(max(abs(feat-source.X(idx,:,:)),[],'all')<1e-10);
        y0=(log1p(source.n(idx,:)/st.nscale)-st.nmean)/st.nstd;
        assert(max(abs(y0-source.Y(idx,:)))<1e-12);
    end
    assert(b>=last);
    enter=prev-(b-last)/1000*d.q*d.ramp;
    f=char(fullfile(out,sprintf('case%04d.mat',k)));
    if isfile(f)
        rec=load(f); a=rec.a;
        assert(rec.case_id==k && rec.ef==ef && rec.last==last && a.V==V && isequal(a.us(:,1),enter));
    else
        pred=@(u) call16(model,features16(d,u,V,st),st).';
        a=iterate16(d,V,enter,.5,201,2,pred);
        assert(a.updates==size(a.us,2)-1);
        % Preserve step numbers even on trajectories ending in a failed update.
        pick=unique([1 2 4 8 16 64 256 1024 a.updates]);
        pick=pick(pick<=a.updates);
        us=a.us(:,pick+1);
        keep=all(isfinite(us),1) & max(abs(us),[],1)<1 & ...
            abs(us(end,:)-us(1,:))<real(d.E_max) & all(isfinite(a.ns(:,pick+1)),1);
        labels=nan(size(us));
        for i=find(keep)
            labels(:,i)=rtd_density(d,us(:,i),V,2);
            if smoke
                dense=rtd_density(d,us(:,i),V,3);
                assert(norm(labels(:,i)-dense)<=1e-5*norm(dense),'Check independent quadrature');
            end
        end
        assert(all(isfinite(labels(:,keep)) & labels(:,keep)>=0,'all'));
        rec=struct('case_id',k,'ef',ef,'last',last,'a',a,'steps',pick,'keep',keep,'labels',labels);
        save16(f,rec);
    end
    if a.passed, prev=a.U; last=b; end
    steps{j}=reshape(rec.steps(rec.keep),[],1);
    num=numel(steps{j}); total=total+num;
    if num
        us=a.us(:,steps{j}+1);
        X{j}=features16(d,us,V,st);
        n{j}=rec.labels(:,rec.keep).';
        ids{j}=repmat(k,num,1); last_step{j}=repmat(a.updates,num,1);
        ok{j}=repmat(a.passed,num,1); left{j}=us(1,:).';
    end
    late=nnz(steps{j}>=a.updates-2);
    r=table(k,ef,b,rec.last,a.status,a.updates,numel(rec.steps),num,late,...
        'VariableNames',{'case_id','ef_internal','mV','from_mV','status','updates','sampled','retained','late'});
    summary=[summary;r]; %#ok<AGROW>
    if smoke || mod(j,20)==0 || j==N
        writetable(summary,fullfile(out,'coverage.csv'));
        fprintf('%s cases %d/%d, labels %d, passed %d, latest %s\n',job,j,N,total,nnz(summary.status=="pass"),a.status);
    end
end
use=~cellfun(@isempty,ids);
n=vertcat(n{use}); X=vertcat(X{use}); id=vertcat(ids{use}); step=vertcat(steps{use});
limit=vertcat(last_step{use}); passed=vertcat(ok{use}); left=vertcat(left{use});
Y=(log1p(n/st.nscale)-st.nmean)/st.nstd;
near=step>=limit-2;
assert(total>0 && total==height(X) && size(X,2)==5 && size(X,3)==136);
assert(all(isfinite(X),'all') && all(X(:,1,1)==0) && all(isfinite(Y),'all'));
assert(all(ismember(id,pool)) && all(step<=limit) && sum(near)==sum(summary.late));
assert(size(unique([id step],'rows'),1)==total);
assert(nnz(passed)==sum(summary.retained(summary.status=="pass")));
data=struct('X',X,'Y',Y,'n',n,'st',st,'id',id,'step',step,'limit',limit,'near',near,...
    'passed',passed,'left',left,'weights',meta.weights);
f=char(fullfile(out,'labels.mat'));
if isfile(f), assert(isequaln(load(f),data)); else, save16(f,data); end
save16(char(fullfile(out,'pass.mat')),struct('time',datetime('now'),'job',job,'smoke',smoke,...
    'cases',N,'labels',total,'near',nnz(near),'passed',nnz(passed),'weights',meta.weights));
fprintf('LABELS_COMPLETE %s smoke=%d, %d labels / %d late / %d on successful paths\n',job,smoke,total,nnz(near),nnz(passed));
end
