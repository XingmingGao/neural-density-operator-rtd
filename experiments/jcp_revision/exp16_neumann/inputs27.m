function [M,U]=inputs27(p)
% Read immutable Neumann endpoints. Each entry identifies the solver state,
% not a current reconstructed from a rounded voltage or a plotted profile.
S=struct('block',{},'job',{},'curve',{},'mV',{},'path',{},'K',{});
ref=["TMM","FNO_50","C_50"];
six=[ref,"FNO_1","C_1","FNO_2","C_2"];
arch=[six,"MLP_49","DeepONet_46","UNet_50"];
for job=arch
    stage="run01"; if ismember(job,p.jobs), stage="run02"; end
    for c=0:3
        for b=0:10:350
            request("half",job,c,b,coarse(stage,job,c,b),-1);
        end
    end
end
for job=[arch,"A_50","B_50","AC_50"]
    stage="variants"; if ismember(job,ref), stage="core"; end
    route="pure"; if job=="TMM", route="tmm"; end
    for c=0:3
        for b=0:10:350
            f=fullfile("run02","mixed",stage,job+"__aa_aitken__"+route,sprintf('c%d_b%03d.mat',c,b));
            request("aa_aitken",job,c,b,f,-1);
            if ismember(job,["FNO_50","C_50"])
                for K=0:3, request("fixed",job,c,b,f,K); end
            end
        end
    end
end
for arm=["control","augmented","weighted","near"]
    job="FNO_50_"+arm;
    root=fullfile("run05","evaluation","models","FNO_50");
    for c=0:3
        for b=0:10:350, request("aggregation",job,c,b,coarse(root,job,c,b),-1); end
    end
end
for kind=["turn","ood"]
    root=fullfile("run03",kind,"full");
    points=readtable(fullfile(p.root,root,'points.csv'),'TextType','string');
    for j=1:height(points)
        c=points.curve(j); b=points.mV(j); job=points.job(j); part=points.part(j);
        assert(ismember(job,ref));
        % The incoming state of a continuation belongs to the preceding path.
        if part=="coarse_forward" || (part=="fine_forward" && b==260) || ...
                (part=="coarse_reverse" && b==350)
            f=coarse("run01",job,c,b);
        else
            parent=part;
            if part=="fine_reverse" && b==330, parent="fine_forward"; end
            f=fullfile(root,job,"c"+c,parent+sprintf('_b%03d.mat',b));
        end
        request(part,job,c,b,f,-1);
    end
end
a=readtable(fullfile(p.original,'corrected.csv'));
for j=1:height(a)
    c=a.curve(j); b=a.mV(j);
    request("corrected","TMM",c,b,fullfile("run01","corrected","c"+c,sprintf('b%03d.mat',b)),-1);
end
request("reference380","TMM",0,380,fullfile("run02","case380","reference.mat"),-1);
for job=six
    for rule=["half","aa_aitken"]
        request("case380_"+rule,job,0,380,fullfile("run02","case380",job+"_"+rule+".mat"),-1);
    end
end

M=struct2table(S); n=height(M);
assert(height(unique(M(:,["block","job","curve","mV","K"])))==n);
assert(nnz(M.block=="ood")==336 && nnz(M.block=="fixed")==1152);
M.status=strings(n,1); M.has_state=false(n,1); M.strict=false(n,1);
M.legacy_J=nan(n,1); M.legacy_current_ok=false(n,1); M.ef=reshape(p.ef(M.curve+1),[],1);
U=nan(136,n); prior="";
for i=1:n
    item=S(i); block=item.block;
    if prior~=item.path
        x=load(fullfile(p.root,item.path));
        prior=item.path;
    end
    V=item.mV/1000;
    if block=="reference380"
        e=x.ref; u=e.U; status="pass"; available=true; strict=true;
        h=load(fullfile(p.original,'corrected','c0','b380.mat'),'history');
        assert(isequal(h.history{end}.U,u));
    elseif block=="corrected"
        assert(x.ok && x.mV==item.mV && x.ef==M.ef(i));
        e=x.e; u=x.history{end}.U; status="pass"; available=true; strict=true;
    elseif block=="fixed"
        z=x.fixed{item.K+1}; status=string(z.status); available=status=="fixed_budget";
        e=z.endpoint; u=z.U; strict=z.strict;
        assert(x.job==item.job && z.K==item.K && z.V==V && x.a.ef==M.ef(i));
        if available && item.K==0, assert(isequal(u,x.a.U)); end
    else
        z=x.a; u=z.U; status=string(z.status);
        if isfield(x,'endpoint')
            e=x.endpoint; available=z.passed; ef=x.ef;
        else
            e=z.endpoint; available=z.ok; ef=z.ef;
        end
        if isfield(x,'job')
            assert(x.job==item.job);
        else
            assert(block=="case380_half" || block=="case380_aa_aitken");
            assert(string(x.row.job)==item.job && block=="case380_"+string(x.row.rule));
        end
        assert(z.V==V && ef==M.ef(i) && (status=="pass")==available);
        strict=available;
    end
    M.status(i)=status; M.has_state(i)=available; M.strict(i)=strict;
    if ~available, assert(isempty(e)); continue; end
    assert(isequal(size(u),[136,1]) && isreal(u) && all(isfinite(u)) && ...
        isequal(e.U,u) && isequal(e.v,u-u(1)) && e.V==V && e.muL==M.ef(i)-u(1));
    U(:,i)=u; M.legacy_J(i)=e.J; M.legacy_current_ok(i)=e.current_ok;
end
M.path=replace(M.path,filesep,'/');
fprintf('Stored endpoints: %d of %d entries, including repeated references\n',nnz(M.has_state),n);

    function request(bk,id,curve,mv,src,k)
        S(end+1)=struct('block',bk,'job',id,'curve',curve,'mV',mv,'path',string(src),'K',k);
    end
end

function f=coarse(root,job,c,b)
f=fullfile(root,'paths','coarse',job,"c"+c,sprintf('b%03d.mat',b));
end
