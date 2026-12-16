function P=plan21(p,kind)
% The landmark rule is the original exp5 selection, applied to TMM alone.
kind=string(kind);
if ismember(kind,["half","aa"])
    c=repelem((0:3)',36); b=repmat((0:10:350)',4,1);
    P=table(c,b,repmat("benchmark",144,1),'VariableNames',{'curve','mV','role'});
    return
end
assert(kind=="ood");
file=fullfile(p.data,'mixed','core','TMM__aa_aitken__tmm','attempts.csv');
R=readtable(file,'TextType','string');
S=load(fullfile(p.root,'run03','ood','full','complete.mat'),'M');
P=table;
for c=0:5
    t=S.M(S.M.job=="TMM" & S.M.curve==c,:);
    x=t.mV(:).'; v=x; J=t.J; J(~t.current_ok)=NaN;
    if c<4
        g=R(R.curve==c,:); g.J(~g.current_ok)=NaN;
        v=[g.mV(:).' v]; J=[g.J;J];
    end
    assert(v(1)==0 && all(diff(v)==10));
    ok=v(isfinite(J(:).') & v>0);
    [~,i]=max(J(1+ok/10)); peak=ok(i);
    before=intersect(x,ok(ok<peak)); tail=ok(ok>peak);
    b=[]; labels=strings(0,1);
    if ~isempty(before)
        b=before(1+floor(numel(before)/2)); labels="pre_peak";
    end
    if ismember(peak,x), b(end+1)=peak; labels(end+1,1)="observed_max"; end
    if ~isempty(tail)
        [~,k]=min(J(1+tail/10));
        if ismember(tail(k),x), b(end+1)=tail(k); labels(end+1,1)="post_peak_min"; end
    end
    if ~ismember(x(end),b)
        b(end+1)=x(end); labels(end+1,1)="far_endpoint";
    else
        labels(b==x(end))=labels(b==x(end))+"+far_endpoint";
    end
    if c<4 && ~ismember(x(1),b), b(end+1)=x(1); labels(end+1,1)="extension_start"; end
    for j=intersect([400 410 0],x,'stable')
        if numel(b)<5 && ~ismember(j,b)
            b(end+1)=j; labels(end+1,1)="design_boundary";
        end
    end
    while numel(b)<5
        v2=setdiff(x,b);
        [~,i]=max(min(abs(v2(:)-b),[],2));
        b(end+1)=v2(i); labels(end+1,1)="coverage";
    end
    assert(numel(unique(b))==5 && all(ismember(b,x)));
    P=[P;table(c*ones(5,1),b(:),labels,'VariableNames',{'curve','mV','role'})]; %#ok<AGROW>
end
P=sortrows(P,{'curve','mV'});
end
