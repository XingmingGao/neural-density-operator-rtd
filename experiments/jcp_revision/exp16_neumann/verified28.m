function [M,proof]=verified28(root,batch,tag,data)
% Replace an entire flagged pass, never an individual timing observation.
% The source files are read-only; the caller persists the selection record.
batch=string(batch); tag=string(tag);
assert(~isempty(regexp(char(batch),'^retime_\d{8}_\d{6}$','once')));
base=fullfile(root,batch);
file=fullfile(base,'plan.csv');
options=detectImportOptions(file,'VariableNamingRule','preserve');
options=setvartype(options,[1 3 4],'string');
plan=readtable(file,options);
accepted=readtable(fullfile(base,'accepted.csv'),'TextType','string');
firstLog=fullfile(root,'queue.log');
log=string(fileread(firstLog)); second=string(fileread(fullfile(root,'retime.log')));
assert(contains(log,'ALL_TIMINGS_COMPLETE') && contains(second,"RETIME_QUEUE_COMPLETE run08/"+batch+" "));
assert(height(plan)==9 && height(unique(plan(:,["tag","pass"])))==9 && ...
    height(accepted)==nnz(plan.overlap>0) && all(strcmpi(accepted.queue_sha256,sha28(firstLog))));
assert(isequal(sortrows(accepted(:,["tag","pass"])),sortrows(plan(plan.overlap>0,["tag","pass"]))));
proof=plan(plan.tag==tag,:);
assert(isequal(proof.pass,(1:3)'));
proof.source=repmat(tag+"/full",3,1);
proof.sha256=repmat(sha28(fullfile(root,tag,'full','complete.mat')),3,1);
% Cross-check every recorded overlap against the plan and a boundary margin.
times=regexp(char(log),['OVERLAP ' char(tag) ' full ([0-9T:-]+) PIDs'],'tokens');
fmt="yyyy-MM-dd'T'HH:mm:ss";
hits=zeros(3,1);
for j=1:numel(times)
    t=datetime(times{j}{1},'InputFormat',fmt);
    affected=t>=datetime(proof{:,3},'InputFormat',fmt)-seconds(6) & ...
        t<=datetime(proof{:,4},'InputFormat',fmt)+seconds(6);
    assert(any(affected)); hits=hits+double(affected);
end
assert(isequal(hits,proof.overlap));
M=data.M; assert(all(M.match));
for rep=find(hits>0)'
    info=accepted(accepted.tag==tag & accepted.pass==rep,:);
    assert(height(info)==1);
    id=info.source;
    assert(startsWith(id,tag+"_p"+rep+"_try") && ...
        ~isempty(regexp(char(id),'^(short|half)_p[123]_try[123]$','once')));
    assert(contains(second,"Accepted "+id+" ") && ~contains(second,"OVERLAP "+id+" "));
    f=fullfile(base,id,'complete.mat');
    assert(strcmpi(info.sha256,sha28(f)));
    d=load(f); assert(d.rep==rep && d.tag==tag && isequaln(d.cfg,data.cfg));
    assert(isequal(d.source,fileread(which('retime28'))));
    mask=M.pass==rep;
    original=M(mask,:); required=original.Properties.VariableNames;
    required(strcmp(required,'solve_s'))=[];
    assert(isequaln(original(:,required),d.M(:,required)));
    assert(all(isfinite(d.M.solve_s) & d.M.solve_s>0));
    M.solve_s(mask)=d.M.solve_s;
    proof.source(rep)=batch+"/"+id;
    proof.sha256(rep)=info.sha256;
end
end

function hash=sha28(file)
fid=fopen(file,'rb'); assert(fid>=0);
closeFile=onCleanup(@() fclose(fid));
engine=java.security.MessageDigest.getInstance('SHA-256');
bytes=fread(fid,Inf,'*int8');
v=typecast(engine.digest(bytes),'uint8');
hash=string(reshape(dec2hex(v,2).',1,[]));
end
