% clear all;
% clc;

% core_num =24;
% parpool('local',core_num);

warning('off');
% tic;
solver_tolerance = 1e-6;
p0_root = fileparts(fileparts(mfilename("fullpath")));
run_id = 'MLP_PURE_UNIFORM_1E6_20260803';
ef_text = string(getenv("P0_EF"));
if strlength(ef_text) == 0
    ef_values = [0.023953, 0.067097, 0.098348, 0.123456];
else
    ef_values = str2double(ef_text);
    if ~isfinite(ef_values)
        error("dlmd:invalidEf", "Invalid P0_EF value: %s", ef_text);
    end
end
p0_checkpoint_metadata();

% nm = 1e-9;%
% ev = 1.60218e-19;
% me = 9.10956e-31;
% h_bar = (6.626/2/pi)*1e-34;
% K_B = 1.380650524e-23;
% T = 300; 
% q = 1.60218e-19;

nm = 1;%nm
h_bar = 1.05467;%nm
ev = 1.60218;%
q = 1.60218;%电荷量e-19
me = 9.10938;%
K_B = 1.380650524e-4;%e-23
T = 300;%温度
epsilon=0.08854187817;

% E_f = 0.11268;
L = 135;
U_b = 0:0.01:0.35;
% sl = 0.27;
sl = 0.3;

bcxs = 1; % 0.565���ָ���
% for bcxs = 1 %[2,4,8] %[1,2,4,8,16]
for E_f = ef_values
    output_dir = fullfile(p0_root, "raw_results", ...
        sprintf("Ef%0.6f_IV", E_f));
    if ~isfolder(output_dir)
        mkdir(output_dir);
    end
    existing_results = dir(fullfile(output_dir, "*.mat"));
    if ~isempty(existing_results)
        error("dlmd:outputNotEmpty", ...
            "Uniform-1e-6 output directory is not empty: %s", output_dir);
    end
    
    fprintf('当前计算网格密度为%d\n',bcxs);

    delta_x = 1/bcxs * nm;
    J = 135*bcxs ;

    J1 =60*bcxs+1;%第一个势垒开始
    J2 =65*bcxs+1;%第一个势垒结束
    J3 =70*bcxs+1;%第2个势垒开始
    J4 =75*bcxs+1;%第2个势垒结束
    JJ1 =50*bcxs+1;%左侧轻掺杂节点
    JJ2 = 85*bcxs+1;%右侧轻掺杂节点
 
    %质量
    m =0.067*me*ones(J,1);
    % m = zeros(J,1);%%注意m都是隔点 m(j) = m_{j-1/2}
    % for j = 1:J
    %     if (j <=J2) && (j >J1)
    %         m(j) = 0.0912*me;
    %     elseif (j <=J4) && (j >J3)
    %         m(j) = 0.0912*me;
    %     else
    %         m(j) = 0.067*me ;
    %     end
    % end
    %x<0����
    m1 = 0.067*me;
    %x>L����
    m2 = 0.067*me;

    varepsilon=11.4*epsilon*ones(J+1,1);%介电常数

    % varepsilon=zeros(J+1,1);%介电常数
    % for j = 1:J+1
    %     if (j <=J2) && (j > J1)
    %         varepsilon(j) = 12.03*epsilon;
    %     elseif (j <=J4) && (j > J3)
    %         varepsilon(j) = 12.03*epsilon;
    %     else
    %         varepsilon(j) = 12.9*epsilon;
    %     end
    % end

    
    V_intal = zeros(J+1,1);%V(j) = V_{j-1}
    VL_intal = zeros(J+1,1);%������
    VR_intal = zeros(J+1,1);%�Ҽ���

    %%%����
    for j = 1:J+1
        %��������
        if (j < J2) && (j >J1)
            V_intal(j) = sl*ev;
        elseif (j < J4) && (j >J3)
            V_intal(j) = sl*ev;
        else
            V_intal(j) =0;
        end
    end
    for j = 1:J+1
        if (j~=J1) && (j~=J2)&& (j~=J3)&& (j~=J4)
            VL_intal(j) = V_intal(j);
            VR_intal(j) = V_intal(j);
        end
    end
    VL_intal(J1) = 0*ev;
    %VR(J1) = 0.27*1.6e-19 ;
    VR_intal(J1) = sl*ev;
    VL_intal(J2) = sl*ev ;
    %VL(J2) = 0.27*1.6e-19 ;
    VR_intal(J2) = 0*ev ;
    VL_intal(J3) = 0*ev ;
    %VR(J1) = 0.27*1.6e-19 ;
    VR_intal(J3) = sl*ev ;
    VL_intal(J4) = sl*ev ;
    %VL(J2) = 0.27*1.6e-19 ;
    VR_intal(J4) = 0*ev;
    V=V_intal;
    VL = VL_intal;
    VR = VR_intal;

    % %ĥ������
    % x = 0:delta_x:135;
    % for j =1:J+1
    %     V_intal(j) =1/(1+exp(5*(x(j)-65)))-1/(1+exp(5*(x(j)-60)))+1/(1+exp(5*(x(j)-75)))-1/(1+exp(5*(x(j)-70)));
    %     V_intal(j) =sl*ev*V_intal(j);
    % end
    % %plot(x,V_intal);
    % V=V_intal;
    % VL_intal=V_intal;
    % VR_intal=V_intal;
    % VL = VL_intal;
    % VR = VR_intal;
   
    % %%%����������
    % FileName = ['NT1_JX',num2str(bcxs),'_outputuv26.mat'];
    % u=load(FileName).u;
    % x = 0:1/bcxs:135;
    % plot(x,(u+ V_intal)/q); hold on;
% end
% 
% for bcxs = 1
    b = zeros(J,1);%x����
    for j = 1:J
        b(j) = j*delta_x;
    end


    E_max = (0.5+1i*1e-10)*ev;
    % NC = 2*(0.067*me*K_B*T/2/pi/h_bar/h_bar)^(3/2);%*q/K_B/T;
    % n = E_f/K_B/T;
    % F0 = quadgk(@(x) x.^(0.5)./(1+exp(x-n)),0,inf);
    % F0 =  NC*F0*2/sqrt(pi);
    u = zeros(J+1,1);
    nx1 = dznd_k(m1,m2,m,J,VR,VL,b,0,h_bar,u,E_f,E_max,K_B,T);
    F0 = real(nx1(1));
    NX = zeros(J+1,1);%NX(j) =NX_{j-1/2} 
    for j = 1:J+1
        if j<JJ1 
            NX(j)= F0; %1e-3;%F0;%nx(j);
            %         u1(j)= 0;
        elseif j>JJ2 
            NX(j)= F0; %1e-3;%F0;
            %         u1(j)= 0;
        else
            NX(j)= 1e-3*F0 ;%1e-6;%0;%F0 / 20;
        end
    end
    % plot(x,NX);
    % hold on

    % %%% U==0 
    % u = zeros(J+1,1);
    % tic;
    % nx = dznd(m1,m2,m,J,VR,VL,b,0,h_bar,u,E_f,E_max,K_B,T);
    % toc;
    % tic;
    % nx1 = dznd_k(m1,m2,m,J,VR,VL,b,0,h_bar,u,E_f,E_max,K_B,T);
    % toc;
    % x = 0:1/bcxs:135;
    % plot(x,nx,x,nx1);hold on;
% end
% 
% a = 0;
% for bcxs =[1,2,4,8,16]
    I_b = zeros(length(U_b),1);

%     num = 1;
%     V_L = -U_b(num)*q;
%     FileName ='NT1_JX1_outputuv61.mat';
%     u=load(FileName).u;
%     u1=zeros(J+1,1);
%     for j = 1:J+1
%         if (j < JJ2) && (j >JJ1)
%             u1(j) = -0.005*q*(j-JJ1-1)/(JJ2-JJ1-1);
%         elseif j>=JJ2
%             u1(j) =  -0.005*q;
%         elseif j<=JJ1
%             u1(j) = 0;
%         end
%     end
%     u=u+u1;
%     [u,I_b(num)]=func(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,b,u,q,K_B,T,error,num,E_max,E_f,delta_x,varepsilon,NX,bcxs);
% end

   % for num = 1 :  length(U_b) % par
   %      V_L = -U_b(num)*q;
   %      u=zeros(J+1,1);
   %      for j = 1:J+1
   %          if (j < JJ2) && (j >JJ1)
   %              u(j) = V_L*(j-JJ1-1)/(JJ2-JJ1-1);
   %          elseif j>=JJ2
   %              u(j) = V_L;
   %          elseif j<=JJ1
   %              u(j) = 0;
   %          end
   %      end
   %      [u,I_b(num)]=func(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,b,u,q,K_B,T,error,num,E_max,E_f,delta_x,varepsilon,NX,bcxs);
   %  end
   %  plot(U_b,I_b);hold on;
   %  save(sprintf('Newton_1_jx%d_uncp_IV.mat',bcxs),'U_b','I_b');


    %%%��������
    %  if bcxs==1
        for num =1:length(U_b)% par
            V_L = -U_b(num)*q;
            if num==1
                u=zeros(J+1,1);
            else
                u1=zeros(J+1,1);
                for j = 1:J+1
                    if (j < JJ2) && (j >JJ1)
                        u1(j) = -0.01*q*(j-JJ1-1)/(JJ2-JJ1-1);
                    elseif j>=JJ2
                        u1(j) = -0.01*q;
                    elseif j<=JJ1
                        u1(j) = 0;
                    end
                end
                u=u+u1;
            end
            [u,I_b(num)]=func(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,b,u,q,K_B,T,solver_tolerance,num,E_max,E_f,delta_x,varepsilon,NX,bcxs,F0,output_dir,run_id);
        end
        fprintf("Completed uniform-1e-6 MLP Ef=%0.6f with %d bias values.\n", ...
            E_f, length(U_b));
        % save(sprintf('Newton_1_jx%d_IV.mat',bcxs),'U_b','I_b');
        checkpoint_metadata = p0_checkpoint_metadata();
        checkpoint_path = checkpoint_metadata.checkpoint_path;
        checkpoint_sha256 = checkpoint_metadata.checkpoint_sha256;
        checkpoint_role = checkpoint_metadata.checkpoint_role;
        timestamp = char(datetime("now", ...
            "Format", "yyyy-MM-dd'T'HH:mm:ss"));
        save(fullfile(output_dir,sprintf('Newton_1_Ef%f_IV.mat',E_f)), ...
            'U_b','I_b','E_f','run_id','checkpoint_path', ...
            'checkpoint_sha256','checkpoint_role','timestamp');
    %  else
    %     %par
    %     parfor num =1:length(U_b)
    %         V_L = -U_b(num)*q;
    %         u = zeros(J+1,1);
    %         FileName = ['NT1_JX',num2str(bcxs/2),'_outputuv' ,num2str(num),'.mat'];
    %         u1=load(FileName).u;
    %         for j = 1:J+1
    %             if mod(j,2)==1
    %                 u(j) = u1((j+1)/2);
    %             else
    %                 u(j) = (u1(j/2)+u1(j/2+1))/2;
    %             end
    %         end
    %         [u,I_b(num)]=func(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,b,u,q,K_B,T,error,num,E_max,E_f,delta_x,varepsilon,NX,bcxs);
    %     end
    %     plot(U_b,I_b);hold on;
    %     save(sprintf('Newton_1_jx%d_IV.mat',bcxs),'U_b','I_b');
    % end
end


% U_b = 0:0.01:0.3;
% I_b = zeros(length(U_b),1);
% for num = 1:length(U_b)
%     FileName = ['NT1_JX4_output' num2str(num)];
%     load(FileName);
%     I_b(num) = J_b;
% end
% plot(U_b,I_b);
% save(sprintf('Newton_jx4_IV.mat'),'I_b','U_b');
% %

%%% T=77KҺ��

% x=0:1:135;
% q =1.602176620898;
% for num =1:31
%       FileName = ['NT1_JX1_outputuv',num2str(num),'.mat'];
%       u=load(FileName).u;
%       plot(x,u/q);
%       axis([0 135 -0.3 0.1]);pause(0.1);
% end
