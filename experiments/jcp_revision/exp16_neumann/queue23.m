function queue23(checkOnly)
% Run only after the main models and all four benchmark curves exist.
% The first 144 points do not depend on the two remaining extension curves.
if nargin<1, checkOnly=false; end
p=config17; first=config16; root=fullfile(p.root,'run06');
jobs=[setdiff(first.jobs,p.jobs,'stable'),p.jobs];
assert(numel(unique(jobs))==18);
for job=jobs
    w=p.original; if ismember(job,p.jobs), w=p.data; end
    m=jsondecode(fileread(fullfile(w,'models',job,'done.json')));
    assert(m.epochs==1500 && string(m.key.job)==job);
    for c=0:3
        d=fullfile(w,'paths','coarse',job,"c"+c);
        for b=0:10:350
            assert(isfile(fullfile(d,sprintf('b%03d.mat',b))),'Incomplete scan %s c%d b%d',job,c,b);
        end
    end
end
for stage=["core","variants"], assert(isfile(fullfile(p.data,'mixed',stage,'pass.mat'))); end
for trial=["endpoints","initial","analysis"]
    marker="complete.mat"; if trial=="analysis", marker="pass.mat"; end
    assert(isfile(fullfile(root,trial,'trial',marker)));
end
assert(isfile(fullfile(root,'refine','half','complete.mat')));
assert(isfile(fullfile(root,'response','half','complete.mat')));
fprintf('CHECKED 18 models, 2592 half-step attempts, both mixed stages and diagnostic trials\n');
if checkOnly, return; end
for kind=["half","aa"]
    clock=tic;
    while ~isfile(fullfile(root,'response',kind,'complete.mat'))
        assert(toc(clock)<10800,'Timed out waiting for %s reference response',kind); pause(20);
    end
    if ~isfile(fullfile(root,'refine',kind,'complete.mat')), refine21(kind); end
    if ~isfile(fullfile(root,'endpoints',kind,'complete.mat')), endpoints21(kind); end
    if isempty(dir(fullfile(root,'analysis',kind,'*','analysis.mat'))), response23(kind,false); end
    if kind=="aa" && ~isfile(fullfile(root,'initial','full','complete.mat')), initial23(false); end
end
fprintf('RESPONSE_QUEUE_COMPLETE\n');
end
