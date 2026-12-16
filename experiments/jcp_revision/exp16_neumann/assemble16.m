function assemble16
p=config16; cases=case_plan(p); K=height(cases);
assert(isfile(fullfile(p.data,'generation_sources.mat')));
freeze16(p,"assembly",["assemble16","features16","transport_frame"]);
x=cell(K,1); y=x; groups=x; ids=x; it=x; Uleft=x;
cases.kept=zeros(K,1); cases.first=strings(K,1);
cases.attempts=zeros(K,1); cases.first_shift_meV=nan(K,1);
for j=1:K
    file=fullfile(p.data,'trajectories',sprintf('ef%06d',cases.id(j)),sprintf('b%03d.mat',cases.mV(j)));
    s=load(file);
    assert(s.b==cases.mV(j) && s.ef==cases.id(j)/1e6 && s.group==cases.split(j));
    cases.first(j)=s.tries{1}.status;
    cases.first_shift_meV(j)=s.tries{1}.shift_meV; cases.attempts(j)=numel(s.tries);
    if s.pick==0, continue; end
    a=s.tries{s.pick}; m=size(a.us,2);
    assert(a.passed && a.V==s.b/1000 && isequal(a.hist(:,1),(0:m-1)'));
    if j==1 || cases.id(j)~=cases.id(j-1) || ~exist('d','var') || d.E_f~=s.ef
        d=rtd_device(s.ef);
    end
    assert(d.F0==s.F0 && a.audit<1e-6 && abs(a.auditNet)<1e-5);
    x{j}=features16(d,a.us,a.V); y{j}=a.ns.';
    assert(all(isfinite(y{j}),'all') && min(y{j},[],'all')>=0);
    cases.kept(j)=m; groups{j}=repmat(find(s.group==["train" "validation" "test"]),m,1);
    ids{j}=j*ones(m,1); it{j}=(0:m-1)'; Uleft{j}=a.us(1,:)';
end
writetable(cases,fullfile(p.data,'coverage.csv'));
X=vertcat(x{:}); n=vertcat(y{:}); group=vertcat(groups{:}); id=vertcat(ids{:});
step=vertcat(it{:}); left=vertcat(Uleft{:});
for j=1:3
    fprintf('group %d: %d states, %d cases\n',j,nnz(group==j),numel(unique(id(group==j))));
end
assert(nnz(cases.kept)>0.95*K && all(ismember(1:3,group)));
tr=group==1;
vals=X(tr,:,1);
st.offset=[0 0 mean(vals(:,3:5),1)];
st.scale=[std(X(tr,1,:),0,'all') 1 std(vals(:,3:5),0,1)];
st.nscale=median(n(tr,:),'all');
Y=log1p(n/st.nscale);
st.nmean=mean(Y(tr,:),'all'); st.nstd=std(Y(tr,:),0,'all');
assert(min([st.scale st.nscale st.nstd])>0);
Y=(Y-st.nmean)/st.nstd;
X=(X-reshape(st.offset,1,[],1))./reshape(st.scale,1,[],1);
assert(all(X(:,1,1)==0) && all(isfinite(X),'all') && all(isfinite(Y),'all'));
pairs=find(tr(1:end-1) & tr(2:end) & diff(step)==1 & diff(id)==0);
dn=n(pairs+1,:)-n(pairs,:);
pairs=pairs(vecnorm(dn,2,2)>0);
epsdir=(.01*median(vecnorm(n(pairs+1,:)-n(pairs,:),2,2)))^2;
assert(epsdir>0 && all(X(pairs,[2 3 5],:)==X(pairs+1,[2 3 5],:),'all'));
fprintf('Matched pairs: %d, omitted cases: %d, first retry: %d\n',numel(pairs),nnz(~cases.kept),nnz(cases.attempts>1));
for i=1:K
    if cases.kept(i)==0, fprintf('EXCLUDED %d %d: %s\n',cases.id(i),cases.mV(i),cases.first(i)); end
end
data=struct('X',X,'Y',Y,'n',n,'group',group,'id',id,'step',step,'left',left,...
    'pairs',pairs,'epsdir',epsdir,'st',st,'channels',{cellstr(p.channels)});
file=fullfile(p.data,'dataset.mat');
if isfile(file), error('Dataset already frozen.'); end
save16(file,data);
end
